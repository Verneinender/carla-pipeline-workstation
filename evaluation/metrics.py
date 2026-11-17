"""步骤 7 的指标核心：IoU、逐帧配对、COCO AP、工作点上的存活/幻觉、分桶比例、按视频 bootstrap、掉帧段。

全部是纯 NumPy 函数：不 import torch / carla / pycocotools，本机 CPU 上就能跑，也能脱离数据做单元测试。

框的约定（与 evaluation/gt.py、evaluation/detections.py 共用）
-------------------------------------------------------------
- 一个框是 float 数组 ``[x1, y1, x2, y2]``，图像像素坐标系：原点在左上角，x 向右、y 向下，单位像素。
- 用**连续像素坐标**：占据第 u 列的像素，左边界是 u、右边界是 u+1。所以宽 = x2 − x1、
  面积 = 宽 × 高，不加 1。这与 COCO 的 ``[x, y, w, h]`` 一致（COCO 的面积就是 w × h），
  换算时 x2 = x + w，不需要任何 ±1 修正。
- 每个类别（"vehicle"、"person"）分别调用这些函数，函数本身不知道类别。

"忽略"真值（gt_ignore = True）
------------------------------
例如被遮挡得太厉害、或者太小的目标：检测器找到它不算功劳，找不到也不算过错。规则：
- 不计入真值总数（不进 recall 的分母）；
- 与它配对上的检测既不算 TP 也不算 FP，直接从 PR 曲线里去掉；
- 一个忽略真值可以被多个检测配对（pycocotools 里 crowd 真值的行为）。

为什么严格照抄 pycocotools
--------------------------
AP 的数值对细节很敏感：检测排序的平局怎么处理、IoU 恰好等于阈值算不算、101 个 recall 点怎么取。
报告里写 "AP = 0.62" 时，别人默认它和 COCO 官方工具算的是同一个东西。所以这里逐行对照
pycocotools 2.0.11 的 ``COCOeval.evaluateImg``（配对）和 ``COCOeval.accumulate``（PR 曲线与插值），
并在 tests/test_metrics.py 里用随机数据与 COCOeval 交叉校验到 1e-9。
唯一的语义差别：pycocotools 的 ignore 只来自 iscrowd，而 crowd 真值的 IoU 分母是"检测框面积"；
我们的忽略真值用普通 IoU，只借用 crowd 的"可被多次配对"规则。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# COCO 的 10 个 IoU 阈值 0.50:0.05:0.95，写法与 pycocotools Params.setDetParams 完全相同。
# 用 linspace 而不是 arange：arange 累加步长会让后面的阈值略大于标称值（pycocotools 源码注释也这么说）。
COCO_IOU_THRS = np.linspace(0.5, 0.95, int(np.round((0.95 - 0.5) / 0.05)) + 1, endpoint=True)
# COCO 的 101 个 recall 采样点 0:0.01:1。
COCO_REC_THRS = np.linspace(0.0, 1.00, int(np.round((1.00 - 0.0) / 0.01)) + 1, endpoint=True)

# 检测状态编码（FrameMatch.det_status）
TP, FP, IGNORED = 1, 0, -1


def _as_boxes(boxes) -> np.ndarray:
    """把输入整理成 (K, 4) float64；空输入（[] 或 shape (0,4)）也变成 (0, 4)。"""
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"框必须是 (K, 4) 的 [x1, y1, x2, y2]，收到形状 {arr.shape}")
    return arr


# --------------------------------------------------------------------------
# IoU
# --------------------------------------------------------------------------
def box_iou(a, b) -> np.ndarray:
    """两组框两两之间的 IoU（交并比）。

    输入 a (N, 4)、b (M, 4)，都是连续像素坐标 [x1, y1, x2, y2]；输出 (N, M)，取值 [0, 1]。
    N 或 M 为 0 时返回形状 (N, M) 的空数组。

    计算顺序与 pycocotools 的 C 实现（maskApi.c 的 bbIou）一致：
    交集宽 = min(x2) − max(x1)，≤ 0 就是不相交；并集 = 面积a + 面积b − 交集。
    这样做的好处是只共享一条边的两个框（例如 [0,0,1,1] 和 [1,0,2,1]）交集宽恰好为 0，IoU = 0，
    符合"连续坐标下它们没有重叠的像素"。两个退化框（面积为 0）之间的 IoU 记为 0 而不是 0/0。
    """
    a = _as_boxes(a)
    b = _as_boxes(b)
    # 广播成 (N, M)：a 沿行、b 沿列
    inter_w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    inter_h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(inter_w, 0.0, None) * np.clip(inter_h, 0.0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.zeros_like(inter)
    np.divide(inter, union, out=iou, where=union > 0)
    return iou


# --------------------------------------------------------------------------
# 单帧配对（COCOeval.evaluateImg）
# --------------------------------------------------------------------------
@dataclass
class FrameMatch:
    """一帧、一个类别、一个 IoU 阈值下的配对结果。

    检测相关的数组都按"保留下来的检测"排列：先按分数降序（稳定排序，分数相同时保持输入顺序），
    再截断到 max_dets 个。det_index 给出它们在输入里的原始下标，用来对回原始检测。
    """
    det_index: np.ndarray   # (K,) int：保留检测的原始下标，按分数降序
    det_score: np.ndarray   # (K,) float：对应的分数
    det_status: np.ndarray  # (K,) int8：1 = TP，0 = FP，−1 = 配到忽略真值（不计入 PR）
    det_gt: np.ndarray      # (K,) int：配到的真值原始下标，−1 表示没配上
    gt_det: np.ndarray      # (N,) int：每个真值配到的检测原始下标，−1 表示没配上。
                            #   忽略真值可能被多个检测配上，这里记最后一个（分数最低的），
                            #   与 pycocotools 的 gtMatches 一致——它每次配对都覆盖写。
    num_gt: int             # 非忽略真值的个数（recall 的分母在这一帧的份额）


def _prepare_frame(gt_boxes, gt_ignore, det_boxes, det_scores, max_dets: Optional[int]):
    """排序、截断、算 IoU。与阈值无关，所以 coco_ap 对 10 个阈值只做一次。

    返回 (gt_ignore (N,) bool, det_index (K,), det_score (K,), ious (K, N))。
    """
    gt_boxes = _as_boxes(gt_boxes)
    det_boxes = _as_boxes(det_boxes)
    gt_ignore = np.asarray(gt_ignore, dtype=bool).reshape(-1)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    if len(gt_ignore) != len(gt_boxes):
        raise ValueError(f"gt_ignore 长度 {len(gt_ignore)} 与真值框数 {len(gt_boxes)} 不一致")
    if len(det_scores) != len(det_boxes):
        raise ValueError(f"det_scores 长度 {len(det_scores)} 与检测框数 {len(det_boxes)} 不一致")

    # pycocotools: dtind = np.argsort([-d['score'] for d in dt], kind='mergesort')
    # mergesort 是稳定排序：分数相同的检测保持输入顺序。换成默认的 quicksort，平局顺序会变，
    # AP 和"哪个检测拿到真值"都可能变。
    det_index = np.argsort(-det_scores, kind="mergesort")
    if max_dets is not None:
        det_index = det_index[:max_dets]
    ious = box_iou(det_boxes[det_index], gt_boxes)  # (K, N)
    return gt_ignore, det_index, det_scores[det_index], ious


def _greedy_match(gt_ignore: np.ndarray, det_index: np.ndarray, det_score: np.ndarray,
                  ious: np.ndarray, iou_thr: float) -> FrameMatch:
    """在已排好序的检测上做 COCO 贪心配对。ious 是 (K, N)：行 = 排序后的检测，列 = 原始真值下标。

    pycocotools 的内层循环（evaluateImg）是这样的，真值已排成"非忽略在前、忽略在后"（稳定排序）::

        iou = min([t, 1-1e-10]); m = -1
        for gind, g in enumerate(gt):
            if gtm[tind,gind]>0 and not iscrowd[gind]: continue      # 已配过的普通真值跳过
            if m>-1 and gtIg[m]==0 and gtIg[gind]==1: break         # 已配上普通真值，就不看忽略真值
            if ious[dind,gind] < iou: continue                       # 注意是 <：等于当前最好值也会替换
            iou=ious[dind,gind]; m=gind

    逐条翻译成"每个检测一次向量运算"：
    1. 先在"未配过的非忽略真值"里找 IoU ≥ 阈值的；有的话取 IoU 最大的那个。
       平局时取**排在最后**的那个——因为比较是 ``<``，后面遇到的相等值会覆盖前面的 m。
       非忽略真值在排序后保持原始顺序，所以"最后"就是原始下标最大的那个。
    2. 第 1 步一个都没有，才去忽略真值里找（同样 ≥ 阈值、取最大、平局取最后）。
       忽略真值即使已被配过也照样参与（对应 ``not iscrowd`` 那个条件）。
    3. 阈值用 min(iou_thr, 1 − 1e-10)：IoU 恰好等于阈值算配上；阈值 1.0 时允许浮点误差。
    """
    num_kept, num_gt_all = ious.shape
    thr = min(float(iou_thr), 1.0 - 1e-10)

    det_status = np.full(num_kept, FP, dtype=np.int8)
    det_gt = np.full(num_kept, -1, dtype=np.int64)
    gt_det = np.full(num_gt_all, -1, dtype=np.int64)
    regular = ~gt_ignore

    for k in range(num_kept):           # 按分数从高到低，高分检测先挑
        row = ious[k]
        m = -1
        # 第 1 步：未配过的非忽略真值
        cand = regular & (gt_det < 0) & (row >= thr)
        if not cand.any():
            # 第 2 步：忽略真值（可重复配对）
            cand = gt_ignore & (row >= thr)
        if cand.any():
            best = row[cand].max()
            m = int(np.flatnonzero(cand & (row == best))[-1])   # 平局取原始下标最大者，见上
        if m < 0:
            continue                     # 没配上：保持 FP
        det_gt[k] = m
        det_status[k] = IGNORED if gt_ignore[m] else TP
        gt_det[m] = det_index[k]         # 忽略真值被再次配上时覆盖，与 pycocotools 相同

    return FrameMatch(
        det_index=det_index.astype(np.int64),
        det_score=det_score,
        det_status=det_status,
        det_gt=det_gt,
        gt_det=gt_det,
        num_gt=int(regular.sum()),
    )


def match_frame(gt_boxes, gt_ignore, det_boxes, det_scores, iou_thr: float,
                max_dets: Optional[int] = 100) -> FrameMatch:
    """单帧、单类别、单个 IoU 阈值的贪心配对，规则与 pycocotools COCOeval.evaluateImg 相同。

    参数
    - gt_boxes (N, 4)、gt_ignore (N,) bool：真值框与忽略标记；N 可以为 0。
    - det_boxes (M, 4)、det_scores (M,)：检测框与分数；M 可以为 0。
    - iou_thr：IoU ≥ iou_thr 算配上（等于也算）。
    - max_dets：按分数保留前几个检测，COCO 默认 100；None 表示不截断。

    规则：检测按分数降序（稳定排序）逐个挑真值，每个检测只拿一个、每个非忽略真值只给一个检测；
    优先配非忽略真值（哪怕和某个忽略真值的 IoU 更高），配不上才看忽略真值。
    这是"高分检测先挑"的贪心，不是全局最优匹配——COCO 就是这么定义的。
    """
    gt_ignore, det_index, det_score, ious = _prepare_frame(
        gt_boxes, gt_ignore, det_boxes, det_scores, max_dets)
    return _greedy_match(gt_ignore, det_index, det_score, ious, iou_thr)


# --------------------------------------------------------------------------
# 多帧汇总成 PR 曲线（COCOeval.accumulate）
# --------------------------------------------------------------------------
@dataclass
class PRCurve:
    """把检测按分数从高到低逐个"放进来"时的 precision / recall 序列。

    第 i 个元素表示：只保留分数最高的 i+1 个（非忽略）检测时的 precision 与 recall。
    """
    precision: np.ndarray  # (D,) tp / (tp + fp + eps)
    recall: np.ndarray     # (D,) tp / num_gt；num_gt = 0 时全是 nan
    scores: np.ndarray     # (D,) 对应检测的分数，降序
    num_gt: int            # 所有帧的非忽略真值总数


def accumulate(matches: Sequence[FrameMatch]) -> PRCurve:
    """把多帧（同一类别、同一 IoU 阈值）的配对结果汇总成一条 PR 曲线。

    与 pycocotools 的 accumulate 对应：
    1. 按帧顺序拼接各帧保留检测的分数与状态；
    2. 用 ``np.argsort(-scores, kind="mergesort")`` 排序——稳定排序，分数平局时先按帧顺序、
       再按帧内顺序，这样平局的先后才和 pycocotools 一致；
    3. 累计 TP、FP：precision = tp / (tp + fp + np.spacing(1))，recall = tp / num_gt。
       分母加 np.spacing(1)（约 2.2e-16）是照抄 pycocotools，所以"全对"时 precision 是
       1/(1+2.2e-16) 而不是精确的 1。

    与 pycocotools 的一处写法差别：它把忽略检测也排进序列、在累加时当作既非 TP 也非 FP；
    我们在排序前直接去掉。稳定排序下去掉元素不改变其余元素的相对顺序，被忽略的位置只会复制
    前一个 (precision, recall)，对包络和 101 点插值没有影响，所以 AP 完全相同（交叉校验验证过）。
    """
    if len(matches) == 0:
        empty = np.zeros(0)
        return PRCurve(precision=empty, recall=empty, scores=empty, num_gt=0)
    scores = np.concatenate([m.det_score for m in matches]).astype(np.float64)
    status = np.concatenate([m.det_status for m in matches])
    num_gt = int(sum(m.num_gt for m in matches))

    keep = status != IGNORED
    scores, status = scores[keep], status[keep]
    order = np.argsort(-scores, kind="mergesort")
    scores, status = scores[order], status[order]

    tp = np.cumsum(status == TP).astype(np.float64)
    fp = np.cumsum(status == FP).astype(np.float64)
    precision = tp / (fp + tp + np.spacing(1))
    if num_gt > 0:
        recall = tp / num_gt
    else:
        recall = np.full_like(tp, np.nan)   # 没有真值时 recall 无定义；AP 由 average_precision 返回 nan
    return PRCurve(precision=precision, recall=recall, scores=scores, num_gt=num_gt)


def average_precision(precision, recall, num_gt: int) -> float:
    """COCO 的 101 点插值 AP。

    1. 包络：把 precision 变成从右往左的累计最大值，即 p_env[i] = max(p[i:])。
       含义是"想要 recall 至少这么高时，最好能达到的 precision"，去掉 PR 曲线的锯齿。
    2. 在 recall 阈值 r ∈ {0, 0.01, ..., 1} 上取值：找第一个 recall ≥ r 的位置
       （``np.searchsorted(recall, r, side="left")``），取那里的包络值；
       recall 达不到 r（下标越界）的点记 0。
    3. 101 个值求平均。

    num_gt = 0 时返回 nan（pycocotools 在 eval["precision"] 里记 −1，表示"这个类别没有真值，不参与平均"）；
    调用方决定是跳过还是报告。这里单独传 num_gt，是因为没有真值时 recall 本身就无定义。
    """
    if num_gt == 0:
        return float("nan")
    precision = np.asarray(precision, dtype=np.float64)
    recall = np.asarray(recall, dtype=np.float64)
    # 从右往左的累计最大值；等价于 pycocotools 的
    #   for i in range(nd-1, 0, -1): if pr[i] > pr[i-1]: pr[i-1] = pr[i]
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    inds = np.searchsorted(recall, COCO_REC_THRS, side="left")
    q = np.zeros(len(COCO_REC_THRS))
    reachable = inds < len(envelope)   # pycocotools 用 try/except IndexError 实现同样的"取不到记 0"
    q[reachable] = envelope[inds[reachable]]
    return float(np.mean(q))


def coco_ap(frames: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
            iou_thrs: Optional[np.ndarray] = None, max_dets: int = 100) -> Dict[str, object]:
    """一个类别在一组帧上的 COCO AP（相当于 COCOeval 的 bbox、areaRng=all、maxDets=100）。

    frames：每帧一个 (gt_boxes (N,4), gt_ignore (N,), det_boxes (M,4), det_scores (M,))，
    帧的顺序会影响分数平局时的先后（与 pycocotools 里按 image id 的顺序对应）。
    iou_thrs：默认 COCO 的 0.50:0.05:0.95。

    返回 dict：
    - "AP"：各 IoU 阈值 AP 的平均（COCO 的主指标 AP@[.50:.95]）；
    - "AP50"、"AP75"：阈值 0.5、0.75 处的 AP（iou_thrs 里没有这个阈值时为 nan）；
    - "AP_per_iou"：(T,) 各阈值的 AP，与 "iou_thrs" 一一对应；
    - "iou_thrs"：(T,) 所用的阈值；
    - "num_gt"：非忽略真值总数；
    - "num_det"：参与配对的检测总数（每帧截断到 max_dets 之后，含配到忽略真值的检测）。
    num_gt = 0 时所有 AP 都是 nan。
    """
    iou_thrs = COCO_IOU_THRS if iou_thrs is None else np.asarray(iou_thrs, dtype=np.float64)
    # 排序、截断、IoU 与阈值无关，每帧只算一次
    prepared = [_prepare_frame(g, ig, d, s, max_dets) for (g, ig, d, s) in frames]

    ap_per_iou = np.empty(len(iou_thrs))
    num_gt = 0
    for t, thr in enumerate(iou_thrs):
        matches = [_greedy_match(ig, di, ds, ious, thr) for (ig, di, ds, ious) in prepared]
        curve = accumulate(matches)
        num_gt = curve.num_gt   # 与阈值无关，每次都一样
        ap_per_iou[t] = average_precision(curve.precision, curve.recall, curve.num_gt)

    def _at(value: float) -> float:
        hit = np.flatnonzero(np.isclose(iou_thrs, value))
        return float(ap_per_iou[hit[0]]) if len(hit) else float("nan")

    return {
        "AP": float(np.mean(ap_per_iou)) if num_gt > 0 else float("nan"),
        "AP50": _at(0.5),
        "AP75": _at(0.75),
        "AP_per_iou": ap_per_iou,
        "iou_thrs": iou_thrs,
        "num_gt": num_gt,
        "num_det": int(sum(len(p[1]) for p in prepared)),
    }


# --------------------------------------------------------------------------
# 工作点：固定分数阈值下的存活与幻觉
# --------------------------------------------------------------------------
@dataclass
class OperatingPoint:
    """一帧在固定分数阈值下的结果。"""
    gt_survived: np.ndarray  # (N,) bool：真值是否被（分数 ≥ 阈值的）检测配上。忽略真值也照实填写，由调用方决定用不用
    num_hallucinated: int    # 分数 ≥ 阈值、却没配上任何真值（含忽略真值）的检测数，即状态为 FP 的检测数


def operating_point(gt_boxes, gt_ignore, det_boxes, det_scores, score_thr: float,
                    iou_thr: float = 0.5) -> OperatingPoint:
    """固定分数阈值 score_thr（检测器"实际部署"时的工作点）下，一帧的存活与幻觉。

    做法：**先只保留分数 ≥ score_thr 的检测，再用 match_frame 配对**（不截断检测个数）。

    为什么先过滤再配对，而不是复用 AP 的配对结果（所有分数的检测一起配）：
    - AP 配对里，一个真值可能只被一个低分检测配上（比如分数 0.1）。直接读 gt_det 会把它当成"存活"，
      但在工作点上检测器根本没有输出这个框。
    - AP 配对里的低分 FP 会被算进幻觉，而工作点上它们被阈值挡掉了。
    - 先过滤之后，"存活"和"幻觉"可以直接从配对结果读出来，不需要再回头逐个查分数，不容易漏。
    补充一点：COCO 的贪心按分数从高到低处理，所以分数 ≥ 阈值的检测在两种做法下配到的真值其实相同——
    低分检测排在后面，没有机会抢走高分检测的真值。两种做法的差别全在上面两条"记账"上。
    不截断（max_dets=None）是因为工作点关心的是阈值以上的全部输出；COCO 的 100 个上限是为 AP 设的。
    """
    det_boxes = _as_boxes(det_boxes)
    det_scores = np.asarray(det_scores, dtype=np.float64).reshape(-1)
    keep = det_scores >= score_thr
    match = match_frame(gt_boxes, gt_ignore, det_boxes[keep], det_scores[keep], iou_thr,
                        max_dets=None)
    return OperatingPoint(
        gt_survived=match.gt_det >= 0,
        num_hallucinated=int(np.count_nonzero(match.det_status == FP)),
    )


# --------------------------------------------------------------------------
# 分桶比例
# --------------------------------------------------------------------------
def binned_rates(values, flags, edges) -> Dict[str, np.ndarray]:
    """按 values 分桶，统计每桶里 flags 为真的比例。例如 values = 目标距离（米）、flags = 是否存活。

    桶是左闭右开：第 i 桶 = [edges[i], edges[i+1])。edges 必须严格递增；最后一个边界可以是 inf。
    落在所有桶之外的值（小于 edges[0]、≥ edges[-1]）和 nan 不计入。

    返回 dict，每项都是长度 len(edges)−1 的数组：
    lo、hi（桶边界）、n（桶内样本数）、k（其中 flags 为真的个数）、rate（k / n；n = 0 时为 nan）。
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    flags = np.asarray(flags, dtype=bool).reshape(-1)
    edges = np.asarray(edges, dtype=np.float64).reshape(-1)
    if len(values) != len(flags):
        raise ValueError(f"values 长度 {len(values)} 与 flags 长度 {len(flags)} 不一致")
    if len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("edges 至少两个，且必须严格递增")

    num_bins = len(edges) - 1
    # side="right" 让恰好等于 edges[i] 的值落进第 i 桶（左闭）；nan 会被排到最后，自然越界被丢掉
    bin_idx = np.searchsorted(edges, values, side="right") - 1
    valid = (bin_idx >= 0) & (bin_idx < num_bins)
    n = np.bincount(bin_idx[valid], minlength=num_bins)
    k = np.bincount(bin_idx[valid], weights=flags[valid].astype(np.float64),
                    minlength=num_bins).astype(np.int64)
    rate = np.full(num_bins, np.nan)
    np.divide(k, n, out=rate, where=n > 0)
    return {"lo": edges[:-1].copy(), "hi": edges[1:].copy(), "n": n, "k": k, "rate": rate}


# --------------------------------------------------------------------------
# 按视频 bootstrap 的比值置信区间
# --------------------------------------------------------------------------
def bootstrap_ratio_ci(numerators, denominators, n_boot: int = 2000, alpha: float = 0.05,
                       seed: int = 0) -> Tuple[float, float, float]:
    """比值 Σ分子 / Σ分母 的点估计和 (1 − alpha) 置信区间，**按组（视频）重采样**。

    每个元素是一个组（一段视频）的汇总，例如分子 = 这段视频里存活的真值数、分母 = 真值总数。
    每次 bootstrap 有放回地抽 G 个组（G = 组数），算一次 Σ分子/Σ分母；n_boot 次之后取
    alpha/2 和 1 − alpha/2 分位数（percentile bootstrap）。

    为什么按视频而不是按帧（或按目标）重采样：
    同一段视频相邻帧几乎相同——同样的车、同样的光照、同样的生成伪影，一帧没检出，下一帧多半也检不出。
    这些帧不是独立样本。按帧重采样等于假装我们有几千个独立观测，算出的区间会窄得不真实；
    真正独立的单位是视频（每段视频有自己的场景、天气、生成随机性），所以以视频为单位抽样。
    视频数少（例如十几段）时区间会很宽，这正是数据量真实的反映。

    点估计用合并比值 Σ分子/Σ分母（每个目标权重相同），不是各视频比值的平均。
    某次抽样的 Σ分母 = 0 时该次比值无定义，丢掉不计；Σ分母总和为 0 时返回三个 nan。
    固定 seed 结果可复现。
    """
    num = np.asarray(numerators, dtype=np.float64).reshape(-1)
    den = np.asarray(denominators, dtype=np.float64).reshape(-1)
    if len(num) != len(den):
        raise ValueError(f"分子 {len(num)} 个、分母 {len(den)} 个，组数不一致")
    if len(num) == 0 or den.sum() == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))   # 每行是一次有放回抽样的组下标
    num_b = num[idx].sum(axis=1)
    den_b = den[idx].sum(axis=1)
    ok = den_b > 0
    ratios = num_b[ok] / den_b[ok]
    lo, hi = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------
# 逐帧掉帧段
# --------------------------------------------------------------------------
def dropout_runs(flags) -> Dict[str, object]:
    """一个目标逐帧"是否存活"的布尔序列 → 掉帧段统计。

    返回 {"internal": [...], "leading": int, "trailing": int}：
    - internal：两侧都有 True 的连续 False 段的长度列表，按时间顺序。这是"时有时无"的闪烁——
      目标前后帧都被检出、中间却丢了，生成视频里的时间不一致最直接地体现在这里。
    - leading：开头连续 False 的帧数（目标刚进入视野时还小、还远，检不出很常见，不算闪烁）。
    - trailing：结尾连续 False 的帧数（离开视野前同理）。

    约定：全 False（从头到尾没检出过）时 leading = 序列长度、internal 为空、trailing = 0，
    即整段都算"开头未检出"，不重复计入 trailing。空序列返回 leading = trailing = 0、internal 为空。
    """
    flags = np.asarray(flags, dtype=bool).reshape(-1)
    hits = np.flatnonzero(flags)
    if len(hits) == 0:
        return {"internal": [], "leading": int(len(flags)), "trailing": 0}
    # 相邻两次检出之间隔了几帧没检出：下标差 − 1；差为 1 表示紧挨着，没有掉帧
    gaps = np.diff(hits) - 1
    return {
        "internal": [int(g) for g in gaps if g > 0],
        "leading": int(hits[0]),
        "trailing": int(len(flags) - 1 - hits[-1]),
    }
