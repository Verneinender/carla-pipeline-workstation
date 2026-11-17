"""步骤 7d：一段视频的标签一致性评估，多段视频的分组汇总，以及"生成视频 vs CARLA 原视频"的配对比较。

纯计算：输入是 gt.load_job_gt 的输出（每帧的 GtBox 列表）和 detections.read_detections 的帧，
不读文件、不画图、不 import carla / torch。文件 I/O 与画图在 report.py 和 scripts/07_eval_labels.py。

三层结果
--------
1. evaluate_video：一段视频 × 每个评估类别（vehicle、person）→ AP、工作点上每个真值的存活明细、幻觉数、
   按距离分桶的存活率、每个 track 的掉帧段。
2. aggregate_groups：生成视频按 (变体, 控制组合) 分组 → 合并存活率及按视频 bootstrap 的置信区间、每帧幻觉数、
   把组内各帧拼起来重新算的 AP；每个生成组再配一个"同场景 CARLA 对照"（只用该组所含场景的原视频，口径相同）
   并给出组 − 对照的差。CARLA 全部场景也汇总成一组，但只作参考（场景构成与生成组不同，不能直接相减）。
3. compare_pairs：每段生成视频与同场景的 CARLA 原视频逐帧比较 → Δ存活率、Δ每帧幻觉数、ΔAP50，
   以及"原视频检出、生成后丢失"等具体帧号；幻觉按位置分来源（split_hallucinations）：
   new（原视频同位置没有，生成新增）、persistent（原视频就有）、removed（原视频的误报在生成后消失）。

两个工作点指标的定义（分数阈值 score_thr、IoU 阈值 iou_thr）
---------------------------------------------------------
- 存活：一个非忽略真值被同一评估类别里分数 ≥ score_thr 的检测以 IoU ≥ iou_thr 配上（COCO 贪心配对）。
  存活率 = 存活的真值数 / 非忽略真值数。它回答"标签说这里有车，生成之后检测器还认不认"。
- 幻觉：分数 ≥ score_thr、却没配上任何真值（含忽略真值）的检测。它回答"生成之后有没有冒出标签里没有的东西"。
  按"每帧幻觉数"报告，因为幻觉没有分母（不像存活率有真值总数），只能按帧数归一化。

为什么生成视频与原视频能逐帧比较
------------------------------
同一场景的各变体用同一个窗口（data_frames 相同），送进 Cosmos 的原视频 _controls/<场景>/rgb.mp4 与生成视频
第 k 帧对应同一个数据帧，真值完全相同。所以 (类别, k, track_id) 在两段视频里是同一个真值，
"原视频检出、生成后丢失"可以精确到帧——同一个检测器在原视频上就漏掉的目标，不算到生成头上。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import metrics as M
from .detections import DetFrame, frame_det_arrays
from .gt import EVAL_CLASSES, GtBox, frame_arrays

# 工作点默认值。
# - score_thr = 0.5：torchvision 检测器示例和常见部署里的取值，分数过半才"相信"这个框；
#   AP 不依赖它（AP 用文件里的全部检测，扫遍所有阈值）。
# - iou_thr = 0.5：PASCAL VOC / COCO AP50 的标准。参照框是可见框（bbox_visible），检测器对半遮挡目标常框出
#   完整轮廓，IoU 天然偏低，0.5 比 0.75 更不容易把"框得合理"误判成丢失。
DEFAULT_SCORE_THR = 0.5
DEFAULT_IOU_THR = 0.5
# 距离分桶（米）：16 个场景窗口里目标距离 4–27 m，10 米一档；最后一档 [30, inf) 留给以后更远的目标。
DEFAULT_BINS_M: Tuple[float, ...] = (0.0, 10.0, 20.0, 30.0, math.inf)
# 幻觉来源判断的阈值（理由见 EvalConfig 的说明）
DEFAULT_REF_SCORE = 0.25
DEFAULT_REF_IOU = 0.3

ROLE_CARLA = "carla"
ROLE_GENERATED = "generated"
# CARLA 原视频（全部场景）那一组的组名。名字里写明"全部场景"：它和只含部分场景的生成组不能直接相减，
# 比较要看每个生成组自己的同场景对照（MatchedReference）。
CARLA_GROUP = "carla_all_scenes"
CARLA_GROUP_NOTE = "全部场景，仅供参考，不能与生成组直接比"

# 工作点上检测的状态名（OpDet.status）
STATUS_NAMES = {M.TP: "TP", M.FP: "FP", M.IGNORED: "ignored"}

# 失败帧的种类（FailureFrame.kind）
KIND_LOST = "lost"                     # 原视频检出、生成后丢失（有原视频对照时）
KIND_MISSED = "missed"                 # 漏检（没有对照时，例如 CARLA 原视频自己的失败）
KIND_HALLUCINATION = "hallucination"   # 幻觉（没有对照时）
KIND_NEW_HALLUCINATION = "new halluc"  # 新增幻觉（有对照时只取 new，不取 persistent）

# 误报的来源（FpOrigin.origin）。前两个给生成视频的误报，后两个给 CARLA 原视频的误报。
ORIGIN_NEW = "new"                 # 原视频同帧同位置没有同类检测：生成可能凭空加了东西
ORIGIN_PERSISTENT = "persistent"   # 原视频同位置就有同类检测：检测器在原视频上就会误报，不归因于生成
ORIGIN_REMOVED = "removed"         # 原视频的误报在生成视频同位置没有了：那处场景内容被改写
ORIGIN_KEPT = "kept"               # 原视频的误报在生成视频同位置还在


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvalConfig:
    """工作点与分桶。AP 不受 score_thr / iou_thr 影响（它用 COCO 的 10 个 IoU 阈值、扫遍所有分数）。

    ref_score、ref_iou 用于给幻觉分来源（split_hallucinations）：生成视频的一个工作点误报，如果 CARLA 原视频
    同一帧有同类别、分数 ≥ ref_score、IoU ≥ ref_iou 的检测，就算"原视频就有"（persistent），否则算"新增"（new）；
    反方向判断原视频的误报在生成视频里是否"消失"（removed）。
    两个阈值都故意比工作点（0.5 / 0.5）低：判断"原视频这里有没有东西"时，只要原视频同位置有个"像"的苗头
    （检测器给了 0.25 分以上、框大致重叠）就不算新增——宁可少报新增，也不要把"原视频本来就有、只是分数
    没过工作点"的误报算到生成头上。同理，生成视频里只要还有个苗头，原视频的误报就不算消失。
    检测文件的推理下限 score_thresh 必须 ≤ ref_score，否则低分的苗头没写进文件，判断会偏向"新增"。
    敏感性（2026-11-17，smoke 包 cut_in_0000 的三段生成视频，ref_score ∈ {0.1, 0.25, 0.5} × ref_iou ∈ {0.1, 0.3, 0.5}）：
    vehicle 的 new 个数稳定（edge_auto 32–34、edge_depth_seg 16–17、edge 0）；person 在 edge_auto 上 59–152 波动——
    人行道上的道具误报又小又密，"同一位置"的判定对阈值敏感，person 的 new 只能当量级看。
    """
    score_thr: float = DEFAULT_SCORE_THR
    iou_thr: float = DEFAULT_IOU_THR
    bins_m: Tuple[float, ...] = DEFAULT_BINS_M
    ref_score: float = DEFAULT_REF_SCORE
    ref_iou: float = DEFAULT_REF_IOU


@dataclass(frozen=True)
class VideoInfo:
    """一段被检测视频的身份。由命令行脚本从 JSONL 文件头和 job.json 拼出来。"""
    name: str                            # 结果里的视频名：carla__<场景> 或 <场景>__<变体>__<控制组合>
    role: str                            # "carla"（送进 Cosmos 的原视频）或 "generated"
    scene: str
    variant: Optional[str] = None        # 生成视频的变体（clear_noon…）；carla 为 None（原视频不属于某个变体）
    combo: Optional[str] = None          # 生成视频的控制组合（edge…）；carla 为 None
    job: Optional[str] = None            # 生成视频的任务名；carla 为 None
    video_file: Optional[str] = None     # 视频文件名（不含目录），画失败样例时用
    data_frames: Tuple[int, ...] = ()    # 视频第 k 帧 = 数据帧 data_frames[k]
    det_score_thresh: Optional[float] = None   # 检测文件头的推理分数下限；None = 未知（不核对）


@dataclass(frozen=True)
class GtOutcome:
    """工作点上一个非忽略真值的结果（gt_detail.csv 的一行）。"""
    video_frame: int                     # 视频帧号 k
    data_frame: int                      # 数据帧号
    track_id: int
    target_role: Optional[str]           # 场景实体名（cutter、walker…），即 GtBox.role
    category: str                        # CARLA 原类别
    eval_class: str
    distance_m: float                    # 到自车的水平距离（米）
    box_h_px: float                      # 可见框高度（像素）
    box: Tuple[float, float, float, float]   # 真值可见框 [x1, y1, x2, y2]，像素
    survived: bool
    det_score: float                     # 配上的检测的分数；没配上为 nan
    det_iou: float                       # 配上的检测与真值的 IoU；没配上为 nan


@dataclass(frozen=True)
class OpDet:
    """工作点上（分数 ≥ score_thr、属于某个评估类别）的一个检测，画失败样例时用。"""
    video_frame: int
    eval_class: str
    box: Tuple[float, float, float, float]   # [x1, y1, x2, y2]，像素
    score: float
    status: str                          # "TP" / "FP"（幻觉）/ "ignored"（落在忽略真值上）
    track_id: Optional[int]              # 配上的真值的 track_id；FP 为 None


@dataclass(frozen=True)
class TrackDropout:
    """一个 track 在一段视频里的逐帧存活序列与掉帧段（metrics.dropout_runs）。

    序列只取该 track 作为非忽略真值出现的帧：中间被完全遮挡（不在真值里）或被忽略的帧直接跳过，
    不算"掉帧"——那些帧上检测器本来就不该被要求找到它。所以 internal 的长度单位是"观测次数"，
    在目标连续可见时就等于帧数。
    """
    track_id: int
    target_role: Optional[str]
    eval_class: str
    frames: Tuple[int, ...]              # 参与统计的视频帧号，升序
    survived: Tuple[bool, ...]           # 与 frames 一一对应
    internal: Tuple[int, ...]            # 两侧都检出、中间丢掉的段长（闪烁）
    leading: int                         # 开头连续未检出的次数
    trailing: int                        # 结尾连续未检出的次数


@dataclass
class ClassResult:
    """一段视频、一个评估类别的结果。"""
    eval_class: str
    num_frames: int
    num_gt: int                          # 非忽略真值数（存活率的分母）
    num_ignored: int                     # 忽略真值数（只报告，不参与任何指标）
    num_survived: int
    num_hallucinated: int
    halluc_by_frame: np.ndarray          # (num_frames,) int：每帧幻觉数
    ap: float                            # AP@[.50:.95]；num_gt = 0 时为 nan
    ap50: float
    ap75: float
    by_distance: Dict[str, np.ndarray]   # metrics.binned_rates 的输出（lo、hi、n、k、rate）
    tracks: List[TrackDropout]
    outcomes: List[GtOutcome]            # 每个非忽略真值一条，按 (k, 真值在帧内的顺序)
    op_dets: List[OpDet]                 # 工作点上的全部检测
    # 每帧 (gt_boxes, gt_ignore, det_boxes, det_scores)，coco_ap 的输入；留着给分组时合并重算 AP
    ap_inputs: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = field(repr=False, default_factory=list)

    @property
    def survival_rate(self) -> float:
        return self.num_survived / self.num_gt if self.num_gt > 0 else float("nan")

    @property
    def halluc_per_frame(self) -> float:
        return self.num_hallucinated / self.num_frames if self.num_frames > 0 else float("nan")


@dataclass
class VideoResult:
    info: VideoInfo
    config: EvalConfig
    classes: Dict[str, ClassResult]      # 评估类别 → 结果，顺序同 EVAL_CLASSES
    gt_frames: List[List[GtBox]] = field(repr=False, default_factory=list)   # 原样保留，画图时要用（含忽略真值）

    @property
    def num_frames(self) -> int:
        return len(self.gt_frames)


# ---------------------------------------------------------------------------
# 1. 一段视频
# ---------------------------------------------------------------------------

def evaluate_video(info: VideoInfo, gt_frames: Sequence[Sequence[GtBox]], det_frames: Sequence[DetFrame],
                   config: EvalConfig = EvalConfig()) -> VideoResult:
    """评估一段视频。gt_frames[k] 是第 k 帧的真值（load_job_gt 的输出），det_frames[k] 是第 k 帧的检测。

    帧数必须相同、帧号必须对得上，否则报错：错一帧，所有配对都会错开，而指标看上去仍然"正常"。
    """
    if len(gt_frames) != len(det_frames):
        raise ValueError(f"{info.name}：真值 {len(gt_frames)} 帧，检测 {len(det_frames)} 帧，帧数不一致")
    for k, det in enumerate(det_frames):
        if det.frame != k:
            raise ValueError(f"{info.name}：第 {k} 个检测帧的帧号是 {det.frame}")
    for k, gts in enumerate(gt_frames):
        for g in gts:
            if g.video_frame != k:
                raise ValueError(f"{info.name}：第 {k} 帧的真值里混进了帧 {g.video_frame} 的框")
    if info.data_frames and len(info.data_frames) != len(gt_frames):
        raise ValueError(f"{info.name}：data_frames 有 {len(info.data_frames)} 个，真值有 {len(gt_frames)} 帧")

    classes = {cls: _evaluate_class(gt_frames, det_frames, cls, config) for cls in EVAL_CLASSES}
    return VideoResult(info=info, config=config, classes=classes, gt_frames=[list(g) for g in gt_frames])


def _evaluate_class(gt_frames: Sequence[Sequence[GtBox]], det_frames: Sequence[DetFrame], cls: str,
                    config: EvalConfig) -> ClassResult:
    num_frames = len(gt_frames)
    ap_inputs = []
    outcomes: List[GtOutcome] = []
    op_dets: List[OpDet] = []
    halluc = np.zeros(num_frames, dtype=np.int64)
    num_ignored = 0

    for k in range(num_frames):
        gts = gt_frames[k]
        g = frame_arrays(gts, cls)
        # 该类别的全部检测（文件里已经过了推理时的 score_thresh，通常 0.05）：AP 要用全部分数
        det_boxes, det_scores = frame_det_arrays(det_frames[k], cls)
        ap_inputs.append((g.boxes, g.ignore, det_boxes, det_scores))
        num_ignored += int(g.ignore.sum())

        # 工作点。operating_point 只给出"哪个真值存活、几个幻觉"，明细（配上的是哪个检测、分数和 IoU）
        # 要自己对"过滤后的检测"再做一次同样的配对。两条路必须一致，不一致说明这里理解错了 operating_point。
        op = M.operating_point(g.boxes, g.ignore, det_boxes, det_scores, config.score_thr, config.iou_thr)
        keep = det_scores >= config.score_thr
        kept_boxes, kept_scores = det_boxes[keep], det_scores[keep]
        match = M.match_frame(g.boxes, g.ignore, kept_boxes, kept_scores, config.iou_thr, max_dets=None)
        if not (np.array_equal(op.gt_survived, match.gt_det >= 0)
                and op.num_hallucinated == int(np.count_nonzero(match.det_status == M.FP))):
            raise RuntimeError(f"第 {k} 帧 {cls}：operating_point 与 match_frame 的结果不一致")
        halluc[k] = op.num_hallucinated

        # match.gt_det / det_index 都是 kept_* 里的下标；ious 的行 = kept 检测，列 = 该类真值
        ious = M.box_iou(kept_boxes, g.boxes)
        for row, gi in enumerate(g.index):
            if g.ignore[row]:
                continue
            gt = gts[int(gi)]
            j = int(match.gt_det[row])
            outcomes.append(GtOutcome(
                video_frame=k, data_frame=gt.data_frame, track_id=gt.track_id, target_role=gt.role,
                category=gt.category, eval_class=cls, distance_m=gt.distance_m, box_h_px=gt.box_h_px,
                box=tuple(float(v) for v in gt.box), survived=j >= 0,
                det_score=float(kept_scores[j]) if j >= 0 else float("nan"),
                det_iou=float(ious[j, row]) if j >= 0 else float("nan"),
            ))
        for pos, j in enumerate(match.det_index):
            gt_row = int(match.det_gt[pos])
            op_dets.append(OpDet(
                video_frame=k, eval_class=cls, box=tuple(float(v) for v in kept_boxes[j]),
                score=float(kept_scores[j]), status=STATUS_NAMES[int(match.det_status[pos])],
                track_id=gts[int(g.index[gt_row])].track_id if gt_row >= 0 else None,
            ))

    num_gt = len(outcomes)
    if num_gt > 0:
        ap = M.coco_ap(ap_inputs)
        ap_all, ap50, ap75 = ap["AP"], ap["AP50"], ap["AP75"]
    else:
        # 没有真值时 AP 无定义（不是 0）：任何检测都只能是 FP，recall 的分母是 0
        ap_all = ap50 = ap75 = float("nan")

    by_distance = M.binned_rates([o.distance_m for o in outcomes], [o.survived for o in outcomes], config.bins_m)
    return ClassResult(
        eval_class=cls, num_frames=num_frames, num_gt=num_gt, num_ignored=num_ignored,
        num_survived=sum(o.survived for o in outcomes), num_hallucinated=int(halluc.sum()),
        halluc_by_frame=halluc, ap=ap_all, ap50=ap50, ap75=ap75, by_distance=by_distance,
        tracks=_track_dropouts(outcomes, cls), outcomes=outcomes, op_dets=op_dets, ap_inputs=ap_inputs,
    )


def _track_dropouts(outcomes: Sequence[GtOutcome], cls: str) -> List[TrackDropout]:
    """按 track_id 把存活序列串起来（outcomes 已按 k 升序），交给 metrics.dropout_runs。"""
    by_track: Dict[int, List[GtOutcome]] = defaultdict(list)
    for o in outcomes:
        by_track[o.track_id].append(o)
    out = []
    for track_id in sorted(by_track):
        seq = sorted(by_track[track_id], key=lambda o: o.video_frame)
        flags = [o.survived for o in seq]
        runs = M.dropout_runs(flags)
        out.append(TrackDropout(
            track_id=track_id, target_role=seq[0].target_role, eval_class=cls,
            frames=tuple(o.video_frame for o in seq), survived=tuple(flags),
            internal=tuple(runs["internal"]), leading=runs["leading"], trailing=runs["trailing"],
        ))
    return out


# ---------------------------------------------------------------------------
# 2. 分组汇总
# ---------------------------------------------------------------------------

def group_label(info: VideoInfo) -> str:
    """分组口径：生成视频按 (变体, 控制组合) 一组，组名 "<变体>/<控制组合>"；CARLA 原视频全部放进 CARLA_GROUP。

    不同场景放进同一组：组内的差异来自场景，组间的差异才来自天气变体与控制组合——这是要比较的东西。
    CARLA_GROUP 含全部场景，只作参考：它和某个生成组的场景构成不同，不能直接相减（见 MatchedReference）。
    """
    if info.role == ROLE_CARLA:
        return CARLA_GROUP
    return f"{info.variant}/{info.combo}"


@dataclass
class PooledStats:
    """一批视频、一个评估类别的合并统计。生成组、它的同场景 CARLA 对照、CARLA 全部场景都用同一个口径算。"""
    videos: Tuple[str, ...]              # 参与的视频名
    n_videos: int
    n_videos_gt: int                     # 其中该类别有真值的视频数（存活率 bootstrap 的抽样单位）
    num_frames: int
    num_gt: int
    num_survived: int
    survival_rate: float                 # Σ存活 / Σ真值
    survival_ci: Tuple[float, float]     # 按视频 bootstrap 的 (1 − alpha) 区间
    num_hallucinated: int
    halluc_per_frame: float              # Σ幻觉 / Σ帧数
    halluc_ci: Tuple[float, float]       # 同上，按视频 bootstrap
    ap: float
    ap50: float
    ap75: float
    by_distance: Dict[str, np.ndarray]   # metrics.binned_rates 的输出


def pool_videos(videos: Sequence[VideoResult], cls: str, bins_m: Sequence[float], n_boot: int = 2000,
                alpha: float = 0.05, seed: int = 0) -> PooledStats:
    """把一批视频在一个类别上合并统计。videos 可以为空（例如某个生成组的场景全都没有 CARLA 对照）：
    这时计数为 0、比值和 AP 都是 nan。

    - 存活率用合并比值 Σ存活/Σ真值（每个真值权重相同），置信区间按视频重采样（metrics.bootstrap_ratio_ci：
      同一段视频的相邻帧高度相关，真正独立的单位是视频）。只有 1 段视频时区间退化成一个点——
      这不是"很确定"，而是"没法估计"，所以同时输出 n_videos_gt，读表的人要看它。
    - 存活率只用该类别有真值的视频抽样：没有真值的视频对比值没有贡献，放进去只会让某些抽样的分母为 0。
      每帧幻觉数则用全部视频：没有行人真值的视频里冒出一个"行人"同样是幻觉。
    - AP 把所有视频的帧拼在一起重新算 coco_ap，而不是对各视频的 AP 求平均：
      (1) AP 不是可加的量。各视频 AP 的平均给每段视频相同权重，与真值多少无关，一段只有几个真值的视频
          和一段有上百个的分量一样；
      (2) 合并计算时，不同视频的检测按同一个分数排序，检测器"在一段视频里 0.6 分就靠得住、在另一段里
          0.9 分还是错的"这种跨视频的分数不一致会体现在 AP 里——部署时用的正是同一个阈值；
      (3) 某段视频没有该类真值时它的 AP 是 nan，求平均要特判，而它的幻觉检测在合并计算里自然算作 FP。
      COCO 官方也是在整个数据集上合并计算，而不是逐张图求 AP 再平均。
    """
    videos = sorted(videos, key=lambda r: r.info.name)
    crs = [v.classes[cls] for v in videos]
    with_gt = [c for c in crs if c.num_gt > 0]
    surv, surv_lo, surv_hi = M.bootstrap_ratio_ci(
        [c.num_survived for c in with_gt], [c.num_gt for c in with_gt], n_boot, alpha, seed)
    hall, hall_lo, hall_hi = M.bootstrap_ratio_ci(
        [c.num_hallucinated for c in crs], [c.num_frames for c in crs], n_boot, alpha, seed)
    num_gt = sum(c.num_gt for c in crs)
    if num_gt > 0:
        # 按视频名、再按帧号的顺序拼接；顺序只影响分数完全相同时的先后（与 pycocotools 按 image id 一致）
        ap = M.coco_ap([x for c in crs for x in c.ap_inputs])
        ap_all, ap50, ap75 = ap["AP"], ap["AP50"], ap["AP75"]
    else:
        ap_all = ap50 = ap75 = float("nan")
    outcomes = [o for c in crs for o in c.outcomes]
    return PooledStats(
        videos=tuple(v.info.name for v in videos), n_videos=len(videos), n_videos_gt=len(with_gt),
        num_frames=sum(c.num_frames for c in crs), num_gt=num_gt,
        num_survived=sum(c.num_survived for c in crs),
        survival_rate=surv, survival_ci=(surv_lo, surv_hi),
        num_hallucinated=sum(c.num_hallucinated for c in crs),
        halluc_per_frame=hall, halluc_ci=(hall_lo, hall_hi),
        ap=ap_all, ap50=ap50, ap75=ap75,
        by_distance=M.binned_rates([o.distance_m for o in outcomes], [o.survived for o in outcomes], bins_m),
    )


@dataclass
class MatchedReference:
    """一个生成组（一个类别）的"同场景 CARLA 对照"。Δ = 生成 − 对照。

    为什么不直接拿 CARLA 全部场景比：不同场景的目标距离、大小、类别分布不同（例如 smoke 包里 vehicle 的
    [20,30) 米桶全部来自 lead_brake），生成组只含部分场景时，两者之差会混进"场景构成不同"，而不只是生成造成的变化。
    所以对照只取该组里出现的场景的 CARLA 原视频（每个场景一段），两边口径完全相同（pool_videos）。

    某个场景缺 CARLA 检测结果时，该场景的生成视频也不进入比较（generated 只含 scenes 里的场景），
    否则两边的场景构成又不一样了；组本身的数字（GroupClassResult.stats）仍包含全部生成视频。
    """
    scenes: Tuple[str, ...]              # 进入比较的场景（组里出现、且有 CARLA 结果）
    missing_scenes: Tuple[str, ...]      # 组里出现、但没有 CARLA 检测结果的场景
    generated: PooledStats               # 组内属于 scenes 的生成视频；没有缺失场景时与组本身相同
    carla: PooledStats                   # scenes 的 CARLA 原视频
    split: "HallucSplit"                 # generated 里各段视频与各自原视频逐帧比出的 new / persistent / removed 之和

    @property
    def has_reference(self) -> bool:
        return len(self.scenes) > 0

    @property
    def delta_survival(self) -> float:
        return self.generated.survival_rate - self.carla.survival_rate

    @property
    def delta_halluc_per_frame(self) -> float:
        return self.generated.halluc_per_frame - self.carla.halluc_per_frame

    @property
    def delta_ap50(self) -> float:
        return self.generated.ap50 - self.carla.ap50


@dataclass
class GroupClassResult:
    """一组视频、一个评估类别的汇总（groups.csv 的一行）。"""
    group: str
    role: str
    variant: Optional[str]
    combo: Optional[str]
    eval_class: str
    stats: PooledStats                   # 组内全部视频
    matched: Optional[MatchedReference]  # 生成组的同场景 CARLA 对照；CARLA_GROUP 为 None


def aggregate_groups(results: Sequence[VideoResult], n_boot: int = 2000, alpha: float = 0.05,
                     seed: int = 0) -> List[GroupClassResult]:
    """按 group_label 分组汇总（口径见 pool_videos），并给每个生成组配同场景 CARLA 对照（MatchedReference）。

    返回顺序：CARLA_GROUP 在前，其余按组名排序；每组内按 EVAL_CLASSES 的顺序。
    组、对照、CARLA 全部场景用同一个 seed 做 bootstrap，结果可复现。
    """
    if not results:
        return []
    bins_m = results[0].config.bins_m
    refs = carla_by_scene(results)
    by_group: Dict[str, List[VideoResult]] = defaultdict(list)
    for r in results:
        by_group[group_label(r.info)].append(r)
    order = sorted(by_group, key=lambda g: (g != CARLA_GROUP, g))

    out: List[GroupClassResult] = []
    for label in order:
        videos = sorted(by_group[label], key=lambda r: r.info.name)
        first = videos[0].info
        is_carla = label == CARLA_GROUP
        scenes = sorted({v.info.scene for v in videos})
        covered = tuple(s for s in scenes if s in refs)
        missing = tuple(s for s in scenes if s not in refs)
        for cls in EVAL_CLASSES:
            matched = None
            if not is_carla:
                matched_videos = [v for v in videos if v.info.scene in refs]
                matched = MatchedReference(
                    scenes=covered, missing_scenes=missing,
                    generated=pool_videos(matched_videos, cls, bins_m, n_boot, alpha, seed),
                    carla=pool_videos([refs[s] for s in covered], cls, bins_m, n_boot, alpha, seed),
                    # 幻觉来源是配对量：每段生成视频和它自己场景的原视频逐帧比，再把计数加起来
                    split=HallucSplit.combine(
                        [split_hallucinations(v, refs[v.info.scene], cls)[0] for v in matched_videos]),
                )
            out.append(GroupClassResult(
                group=label, role=first.role,
                variant=None if is_carla else first.variant, combo=None if is_carla else first.combo,
                eval_class=cls, stats=pool_videos(videos, cls, bins_m, n_boot, alpha, seed), matched=matched,
            ))
    return out


# ---------------------------------------------------------------------------
# 3. 配对比较：生成视频 − 同场景 CARLA 原视频
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FpOrigin:
    """一个工作点误报（OpDet.status == "FP"）的来源判断。"""
    det: OpDet
    origin: str                          # 生成视频的误报：ORIGIN_NEW / ORIGIN_PERSISTENT；
                                         # 原视频的误报：ORIGIN_REMOVED / ORIGIN_KEPT
    other_score: float                   # 对方视频同一帧、同类别、与它 IoU ≥ ref_iou 的检测里的最高分；没有时为 0
                                         # （含低于工作点的检测，文件里写了多低就看多低）。≥ ref_score 即"对方也有"


@dataclass
class HallucSplit:
    """一段生成视频（或一组生成视频合计）在一个类别上的幻觉来源计数。

    为什么要分来源：同一个检测器在 CARLA 原视频上本来就有误报（例如人行道上细高的护柱被当成 person），
    生成视频把这些道具改写或抹掉后误报变少，"Δ每帧幻觉"会变成负数，看上去像"生成更好"，其实是场景内容被改了。
    所以把两件事分开数：new = 生成视频在原视频没有东西的位置新冒出的误报（生成凭空加了东西的候选）；
    removed = 原视频的误报在生成视频里消失了（那处场景内容被改写）。persistent 两边都有，不归因于生成。
    """
    num_frames: int
    num_new: int
    num_persistent: int
    num_removed: int
    new_box_h_px: Tuple[float, ...]      # 每个新增误报的框高（像素），看它们是远处的小东西还是近处的大东西
    new_frames: Tuple[int, ...] = ()     # 有新增误报的帧（单段视频时填；合计时为空）
    removed_frames: Tuple[int, ...] = ()  # 有误报消失的帧（同上）

    @property
    def new_per_frame(self) -> float:
        return self.num_new / self.num_frames if self.num_frames > 0 else float("nan")

    @property
    def persistent_per_frame(self) -> float:
        return self.num_persistent / self.num_frames if self.num_frames > 0 else float("nan")

    @property
    def removed_per_frame(self) -> float:
        return self.num_removed / self.num_frames if self.num_frames > 0 else float("nan")

    @property
    def new_box_h_median_px(self) -> float:
        return float(np.median(self.new_box_h_px)) if self.new_box_h_px else float("nan")

    @staticmethod
    def combine(splits: Sequence["HallucSplit"]) -> "HallucSplit":
        """多段视频合计：计数相加、框高拼接（中位数在合并后的全部框上取，不是各段中位数的平均）。"""
        return HallucSplit(
            num_frames=sum(s.num_frames for s in splits), num_new=sum(s.num_new for s in splits),
            num_persistent=sum(s.num_persistent for s in splits), num_removed=sum(s.num_removed for s in splits),
            new_box_h_px=tuple(h for s in splits for h in s.new_box_h_px))


def _other_side_score(box: Sequence[float], other_boxes: np.ndarray, other_scores: np.ndarray,
                      ref_iou: float) -> float:
    """对方视频同帧同类的全部检测里，与 box 的 IoU ≥ ref_iou 的最高分；没有时为 0。"""
    if len(other_boxes) == 0:
        return 0.0
    ious = M.box_iou(np.asarray([box], dtype=np.float64), other_boxes)[0]
    hit = ious >= ref_iou
    return float(other_scores[hit].max()) if hit.any() else 0.0


def _classify_fps(src: ClassResult, other: ClassResult, ref_score: float, ref_iou: float,
                  present: str, absent: str) -> List[FpOrigin]:
    """src 的每个工作点误报，到 other 同一帧找同类、分数 ≥ ref_score、IoU ≥ ref_iou 的检测：找到记 present，否则 absent。

    "对方的检测"用文件里该类别的全部检测（ap_inputs，通常低到 0.05 分），不限于对方的工作点，也不管它在对方那边
    是 TP 还是 FP——问题只是"对方同一位置有没有被检测器看成同类的东西"。类别按评估类别比较（car、truck、bus 都是 vehicle）。
    """
    out = []
    for d in src.op_dets:
        if d.status != "FP":
            continue
        _, _, other_boxes, other_scores = other.ap_inputs[d.video_frame]
        s = _other_side_score(d.box, other_boxes, other_scores, ref_iou)
        out.append(FpOrigin(det=d, origin=present if s >= ref_score else absent, other_score=s))
    return out


def split_hallucinations(gen: VideoResult, ref: VideoResult, cls: str
                         ) -> Tuple[HallucSplit, List[FpOrigin], List[FpOrigin]]:
    """生成视频 vs 同场景原视频，一个类别：把双方的工作点误报按来源分类。阈值取 gen.config 的 ref_score、ref_iou。

    返回 (计数, 生成视频误报的分类 [new / persistent], 原视频误报的分类 [removed / kept])。
    两段视频第 k 帧是同一个数据帧（见模块说明），所以"同一帧同一位置"可以直接比框。

    已知取舍：
    - "原视频同位置有检测"不区分那个检测在原视频里是 TP 还是 FP。所以生成视频在真车附近多出的一个偏移框
      （与真值 IoU < iou_thr、成了误报，但与原视频那辆车的 TP 框 IoU ≥ ref_iou）会算 persistent 而不是 new。
      它确实不是"凭空多出的东西"，符合"宁可少报新增"；代价是 persistent 里混有定位偏差，不全是"原视频就有的误报"。
    - 不是一一配对：原视频同位置的一个检测可以让生成视频的几个误报都算 persistent（反方向同理），
      所以 persistent 与 kept 的个数一般不相等；new + persistent 恒等于生成视频的误报数，removed + kept 恒等于原视频的。
    """
    cfg = gen.config
    for v in (gen, ref):
        thresh = v.info.det_score_thresh
        if thresh is not None and thresh > cfg.ref_score:
            raise ValueError(f"{v.info.name} 的检测文件只保留了分数 ≥ {thresh} 的框，高于 ref_score = {cfg.ref_score}："
                             f"低分的苗头没写进文件，无法判断误报是不是原视频就有")
    g, r = gen.classes[cls], ref.classes[cls]
    if g.num_frames != r.num_frames:
        raise ValueError(f"{gen.info.name} 有 {g.num_frames} 帧，对照 {ref.info.name} 有 {r.num_frames} 帧")
    gen_fps = _classify_fps(g, r, cfg.ref_score, cfg.ref_iou, ORIGIN_PERSISTENT, ORIGIN_NEW)
    ref_fps = _classify_fps(r, g, cfg.ref_score, cfg.ref_iou, ORIGIN_KEPT, ORIGIN_REMOVED)
    new = [f for f in gen_fps if f.origin == ORIGIN_NEW]
    removed = [f for f in ref_fps if f.origin == ORIGIN_REMOVED]
    split = HallucSplit(
        num_frames=g.num_frames, num_new=len(new),
        num_persistent=sum(f.origin == ORIGIN_PERSISTENT for f in gen_fps), num_removed=len(removed),
        new_box_h_px=tuple(f.det.box[3] - f.det.box[1] for f in new),
        new_frames=tuple(sorted({f.det.video_frame for f in new})),
        removed_frames=tuple(sorted({f.det.video_frame for f in removed})))
    return split, gen_fps, ref_fps


@dataclass
class PairedClassResult:
    """一段生成视频与同场景 CARLA 原视频在一个评估类别上的比较（paired.csv 的一行）。Δ = 生成 − 原视频。"""
    video: str
    reference: Optional[str]             # 对照的 carla 视频名；找不到时为 None（"无对照"）
    scene: str
    variant: Optional[str]
    combo: Optional[str]
    eval_class: str
    num_gt: int
    survival_ref: float
    survival_gen: float
    d_survival: float
    halluc_pf_ref: float
    halluc_pf_gen: float
    d_halluc_pf: float
    ap50_ref: float
    ap50_gen: float
    d_ap50: float
    lost_frames: Tuple[int, ...]         # 原视频检出、生成后丢失（至少一个真值如此）的帧
    recovered_frames: Tuple[int, ...]    # 原视频漏检、生成后反而检出的帧（反方向，Δ存活率是两者相抵的结果）
    extra_halluc_frames: Tuple[int, ...]  # 生成视频幻觉数 > 原视频的帧（只比个数，不看位置；按位置分的见 split）
    split: Optional[HallucSplit]         # 幻觉来源 new / persistent / removed；无对照时为 None

    @property
    def has_reference(self) -> bool:
        return self.reference is not None


def _outcome_map(cr: ClassResult) -> Dict[Tuple[int, int], GtOutcome]:
    return {(o.video_frame, o.track_id): o for o in cr.outcomes}


def compare_pair(gen: VideoResult, ref: Optional[VideoResult], cls: str) -> PairedClassResult:
    """一段生成视频 vs 同场景的 CARLA 原视频（ref），一个类别。ref 为 None 时 Δ 全为 nan、帧号列表为空。

    两段视频的真值必须完全相同（同样的 (k, track_id) 集合）——这是逐帧比较的前提，不同就报错，
    说明两段视频的窗口不同（例如 job 的 data_frames 变了）。
    """
    g = gen.classes[cls]
    nan = float("nan")
    base = dict(video=gen.info.name, scene=gen.info.scene, variant=gen.info.variant, combo=gen.info.combo,
                eval_class=cls, num_gt=g.num_gt, survival_gen=g.survival_rate,
                halluc_pf_gen=g.halluc_per_frame, ap50_gen=g.ap50)
    if ref is None:
        return PairedClassResult(reference=None, survival_ref=nan, d_survival=nan, halluc_pf_ref=nan,
                                 d_halluc_pf=nan, ap50_ref=nan, d_ap50=nan, lost_frames=(),
                                 recovered_frames=(), extra_halluc_frames=(), split=None, **base)

    r = ref.classes[cls]
    if r.num_frames != g.num_frames:
        raise ValueError(f"{gen.info.name} 有 {g.num_frames} 帧，对照 {ref.info.name} 有 {r.num_frames} 帧")
    gmap, rmap = _outcome_map(g), _outcome_map(r)
    if gmap.keys() != rmap.keys():
        raise ValueError(f"{gen.info.name} 与对照 {ref.info.name} 的 {cls} 真值不同"
                         f"（(k, track_id) 集合不一致），不能逐帧比较")
    lost = sorted({k for (k, t), o in gmap.items() if rmap[(k, t)].survived and not o.survived})
    recovered = sorted({k for (k, t), o in gmap.items() if not rmap[(k, t)].survived and o.survived})
    extra = [int(k) for k in np.flatnonzero(g.halluc_by_frame > r.halluc_by_frame)]
    return PairedClassResult(
        reference=ref.info.name,
        survival_ref=r.survival_rate, d_survival=g.survival_rate - r.survival_rate,
        halluc_pf_ref=r.halluc_per_frame, d_halluc_pf=g.halluc_per_frame - r.halluc_per_frame,
        ap50_ref=r.ap50, d_ap50=g.ap50 - r.ap50,
        lost_frames=tuple(lost), recovered_frames=tuple(recovered), extra_halluc_frames=tuple(extra),
        split=split_hallucinations(gen, ref, cls)[0], **base)


def carla_by_scene(results: Sequence[VideoResult]) -> Dict[str, VideoResult]:
    """场景 → 该场景的 CARLA 原视频结果。同一场景出现两份 carla 结果时报错（不知道该用哪份）。"""
    out: Dict[str, VideoResult] = {}
    for r in results:
        if r.info.role != ROLE_CARLA:
            continue
        if r.info.scene in out:
            raise ValueError(f"场景 {r.info.scene} 有两份 carla 结果：{out[r.info.scene].info.name}、{r.info.name}")
        out[r.info.scene] = r
    return out


def compare_pairs(results: Sequence[VideoResult]) -> List[PairedClassResult]:
    """每段生成视频（按名字排序）× 每个评估类别，与同场景的 carla 结果比较；找不到对照的行 reference = None。"""
    refs = carla_by_scene(results)
    gens = sorted((r for r in results if r.info.role == ROLE_GENERATED), key=lambda r: r.info.name)
    return [compare_pair(gen, refs.get(gen.info.scene), cls) for gen in gens for cls in EVAL_CLASSES]


# ---------------------------------------------------------------------------
# 4. 挑失败样例帧（画图在 report.py）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FailureFrame:
    video_frame: int
    kind: str                            # KIND_LOST / KIND_MISSED / KIND_NEW_HALLUCINATION / KIND_HALLUCINATION
                                         # （按优先级取最重要的一个）
    reasons: Tuple[str, ...]             # 这一帧所有失败原因，英文短句（cv2.putText 画不了中文）


def _spread(items: Sequence[int], n: int) -> List[int]:
    """从有序列表里均匀挑 n 个（含首尾）。失败帧往往成片出现，只取前 n 个会全挤在视频开头。"""
    if n <= 0:
        return []
    if n >= len(items):
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    idx = np.unique(np.round(np.linspace(0, len(items) - 1, n)).astype(int))
    return [items[i] for i in idx]


def select_failures(result: VideoResult, reference: Optional[VideoResult] = None,
                    max_frames: int = 8) -> List[FailureFrame]:
    """挑最多 max_frames 个最能说明问题的帧，按帧号升序返回。

    有对照（reference = 同场景的 carla 结果）时：
    - 第一优先：原视频检出、生成后丢失（KIND_LOST）——这是归因于生成的漏检；
    - 第二优先：有新增幻觉（ORIGIN_NEW）的帧（KIND_NEW_HALLUCINATION）。persistent 的误报原视频上就有，
      不归因于生成，不占名额（它们仍会画在图上，用另一种颜色，见 report.draw_panel）。
    没有对照时（CARLA 原视频自己的失败，或生成视频找不到对照）：
    - 第一优先：任何漏检（KIND_MISSED）；第二优先：任何幻觉（KIND_HALLUCINATION）。

    名额分配：幻觉最多占一半（max_frames // 2），其余给第一优先；某一类不够时把空位让给另一类。
    不严格"先排满第一优先"，是因为丢失帧常常有几十个，严格排满之后幻觉一帧也上不了图，
    而幻觉是另一种性质的失败，值得至少看到几例。每类内部用 _spread 在时间上均匀挑。
    """
    reasons: Dict[int, List[str]] = defaultdict(list)
    primary, secondary = set(), set()
    for cls in EVAL_CLASSES:
        cr = result.classes[cls]
        if reference is not None:
            rmap = _outcome_map(reference.classes[cls])
            for o in cr.outcomes:
                ro = rmap.get((o.video_frame, o.track_id))
                if ro is not None and ro.survived and not o.survived:
                    primary.add(o.video_frame)
                    reasons[o.video_frame].append(
                        f"lost {cls} t{o.track_id} {o.distance_m:.1f}m (carla {ro.det_score:.2f})")
            _, gen_fps, _ = split_hallucinations(result, reference, cls)
            for f in gen_fps:
                if f.origin == ORIGIN_NEW:
                    secondary.add(f.det.video_frame)
                    reasons[f.det.video_frame].append(
                        f"new halluc {cls} {f.det.score:.2f} (carla {f.other_score:.2f})")
        else:
            for o in cr.outcomes:
                if not o.survived:
                    primary.add(o.video_frame)
                    reasons[o.video_frame].append(f"missed {cls} t{o.track_id} {o.distance_m:.1f}m")
            for d in cr.op_dets:
                if d.status == "FP":
                    secondary.add(d.video_frame)
                    reasons[d.video_frame].append(f"halluc {cls} {d.score:.2f}")

    prim = sorted(primary)
    sec = sorted(secondary - primary)          # 同时是两类的帧算第一优先
    h_quota = min(len(sec), max_frames // 2)
    p_quota = min(len(prim), max_frames - h_quota)
    h_quota = min(len(sec), max_frames - p_quota)   # 第一优先不够时，幻觉补满
    chosen = sorted(_spread(prim, p_quota) + _spread(sec, h_quota))
    first_kind = KIND_LOST if reference is not None else KIND_MISSED
    second_kind = KIND_NEW_HALLUCINATION if reference is not None else KIND_HALLUCINATION
    return [FailureFrame(video_frame=k, kind=first_kind if k in primary else second_kind,
                         reasons=tuple(reasons[k])) for k in chosen]
