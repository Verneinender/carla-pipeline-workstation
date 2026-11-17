"""evaluation/metrics.py 的单元测试。

和 test_geometry.py 一样，每个测试尽量选"手算就知道答案"的情形，让测试本身就是公式的说明。
最后一组测试用随机数据与 pycocotools 的 COCOeval 交叉校验，证明 AP 和逐帧配对与官方实现一致。
运行：pytest -q tests/test_metrics.py
"""
import contextlib
import io
import math

import numpy as np
import pytest

from evaluation import metrics as M

EMPTY = np.zeros((0, 4))


# --------------------------------------------------------------------------
# IoU
# --------------------------------------------------------------------------
def test_iou_hand_computed():
    # [0,0,2,2] 与 [1,1,3,3]：交集是 [1,1,2,2]，面积 1；并集 = 4 + 4 − 1 = 7
    iou = M.box_iou([[0, 0, 2, 2]], [[1, 1, 3, 3]])
    assert iou.shape == (1, 1)
    assert iou[0, 0] == pytest.approx(1 / 7)


def test_iou_disjoint_touching_identical():
    a = np.array([[0, 0, 1, 1]], dtype=float)
    # 完全分开
    assert M.box_iou(a, [[2, 2, 3, 3]])[0, 0] == 0.0
    # 只共享一条边：连续像素坐标下 [0,1) 与 [1,2) 没有公共像素，交集宽 = 1 − 1 = 0
    assert M.box_iou(a, [[1, 0, 2, 1]])[0, 0] == 0.0
    # 完全相同
    assert M.box_iou(a, a)[0, 0] == 1.0


def test_iou_matrix_shape_and_empty():
    a = np.array([[0, 0, 2, 2], [10, 10, 20, 20]], dtype=float)
    b = np.array([[0, 0, 2, 2], [1, 1, 3, 3], [100, 100, 110, 110]], dtype=float)
    iou = M.box_iou(a, b)
    assert iou.shape == (2, 3)
    np.testing.assert_allclose(iou[0], [1.0, 1 / 7, 0.0])
    assert M.box_iou(EMPTY, b).shape == (0, 3)
    assert M.box_iou(a, EMPTY).shape == (2, 0)
    assert M.box_iou([], []).shape == (0, 0)


# --------------------------------------------------------------------------
# 单帧配对
# --------------------------------------------------------------------------
def test_higher_score_wins_even_with_lower_iou():
    # 一个真值，两个检测抢：
    #   检测 0：分数 0.6，与真值完全重合（IoU = 1）
    #   检测 1：分数 0.9，右移 1 像素（交集 9×10 = 90，并集 100 + 100 − 90 = 110，IoU = 0.818）
    # COCO 是"高分先挑"的贪心：检测 1 先处理、先拿走真值，检测 0 只能是 FP——哪怕它的 IoU 更高。
    m = M.match_frame([[0, 0, 10, 10]], [False],
                      [[0, 0, 10, 10], [1, 0, 11, 10]], [0.6, 0.9], iou_thr=0.5)
    np.testing.assert_array_equal(m.det_index, [1, 0])          # 按分数降序
    np.testing.assert_array_equal(m.det_status, [M.TP, M.FP])
    np.testing.assert_array_equal(m.det_gt, [0, -1])
    np.testing.assert_array_equal(m.gt_det, [1])                # 真值 0 被原始下标 1 的检测拿走
    assert m.num_gt == 1


def test_iou_exactly_at_threshold_matches():
    # 真值 [0,0,2,1]（面积 2），检测 [0,0,1,1]（面积 1）：交集 1，并集 2，IoU 恰好 0.5（浮点里也精确）
    gt, det = [[0, 0, 2, 1]], [[0, 0, 1, 1]]
    assert M.box_iou(det, gt)[0, 0] == 0.5
    # pycocotools 的判断是 `if iou < thr: continue`，所以等于阈值算配上
    assert M.match_frame(gt, [False], det, [0.5], iou_thr=0.5).det_status[0] == M.TP
    # 阈值稍高一点就配不上
    assert M.match_frame(gt, [False], det, [0.5], iou_thr=0.5 + 1e-9).det_status[0] == M.FP


def test_ignored_gt_rules():
    # 真值 0：普通，[0,0,10,8]；真值 1：忽略，[0,0,10,10]
    # 两个相同的检测 [0,0,10,10]：与真值 0 的 IoU = 80/100 = 0.8，与真值 1 的 IoU = 1
    gt = [[0, 0, 10, 8], [0, 0, 10, 10]]
    det = [[0, 0, 10, 10], [0, 0, 10, 10]]
    m = M.match_frame(gt, [False, True], det, [0.9, 0.8], iou_thr=0.5)
    # 检测 0：优先配普通真值（尽管和忽略真值 IoU 更高）→ TP
    # 检测 1：普通真值已被占，退而配忽略真值 → 状态 −1（不算 FP）
    np.testing.assert_array_equal(m.det_status, [M.TP, M.IGNORED])
    np.testing.assert_array_equal(m.det_gt, [0, 1])
    assert m.num_gt == 1                                         # 忽略真值不计入总数


def test_ignored_gt_can_absorb_several_detections():
    # 只有一个忽略真值，三个检测都落在它上面：全部被忽略，没有 FP
    m = M.match_frame([[0, 0, 10, 10]], [True],
                      [[0, 0, 10, 10], [1, 0, 10, 10], [0, 1, 10, 10]], [0.9, 0.8, 0.7], iou_thr=0.5)
    np.testing.assert_array_equal(m.det_status, [M.IGNORED] * 3)
    np.testing.assert_array_equal(m.gt_det, [2])   # pycocotools 每次覆盖写，记的是最后（分数最低）一个
    assert m.num_gt == 0


def test_iou_tie_goes_to_later_gt():
    # 两个完全相同的真值，检测与两者 IoU 都是 1。pycocotools 用 `<` 比较，相等的后来者覆盖，
    # 所以拿到的是下标较大的真值 1；第二个检测再拿真值 0。
    gt = [[0, 0, 10, 10], [0, 0, 10, 10]]
    m = M.match_frame(gt, [False, False], [[0, 0, 10, 10]] * 2, [0.9, 0.8], iou_thr=0.5)
    np.testing.assert_array_equal(m.det_gt, [1, 0])
    np.testing.assert_array_equal(m.gt_det, [1, 0])


def test_equal_scores_keep_input_order():
    # 分数相同的检测：稳定排序（mergesort）保持输入顺序，先出现的先挑。
    # 用 30 个而不是 2 个：NumPy 的默认 quicksort 在 ≤ 16 个元素时退化成插入排序，碰巧也是稳定的，
    # 只有元素多了才会打乱平局顺序——2 个检测的测试抓不到"忘了写 kind='mergesort'"这种错误。
    n = 30
    m = M.match_frame([[0, 0, 10, 10]], [False], [[0, 0, 10, 10]] * n, [0.5] * n, iou_thr=0.5)
    np.testing.assert_array_equal(m.det_index, np.arange(n))
    np.testing.assert_array_equal(m.det_status, [M.TP] + [M.FP] * (n - 1))
    np.testing.assert_array_equal(m.gt_det, [0])


def test_max_dets_truncation():
    # 三个检测，只保留分数最高的 2 个。被截掉的是分数 0.1 的那个——哪怕它本来能配上真值 1
    gt = [[0, 0, 10, 10], [20, 0, 30, 10]]
    det = [[0, 0, 10, 10], [50, 50, 60, 60], [20, 0, 30, 10]]
    m = M.match_frame(gt, [False, False], det, [0.9, 0.5, 0.1], iou_thr=0.5, max_dets=2)
    np.testing.assert_array_equal(m.det_index, [0, 1])
    np.testing.assert_array_equal(m.det_status, [M.TP, M.FP])
    np.testing.assert_array_equal(m.gt_det, [0, -1])


def test_empty_frames():
    m = M.match_frame(EMPTY, np.zeros(0, bool), [[0, 0, 1, 1]], [0.3], iou_thr=0.5)
    np.testing.assert_array_equal(m.det_status, [M.FP])          # 没有真值：检测全是 FP
    m = M.match_frame([[0, 0, 1, 1]], [False], EMPTY, np.zeros(0), iou_thr=0.5)
    np.testing.assert_array_equal(m.gt_det, [-1])                # 没有检测：真值全没配上
    assert m.num_gt == 1 and len(m.det_status) == 0


# --------------------------------------------------------------------------
# PR 曲线与 AP
# --------------------------------------------------------------------------
GT_A, GT_B = [0, 0, 10, 10], [20, 0, 30, 10]
FAR = [100, 100, 110, 110]   # 不与任何真值重叠的检测


def _two_frame_example():
    """两帧、共 2 个真值、3 个检测：分数 0.9 (TP)、0.8 (FP)、0.7 (TP)。

    故意拆到两帧里：第 1 帧有真值 A、命中 A 的 0.9 和打空的 0.8；第 2 帧有真值 B、命中 B 的 0.7。
    accumulate 要跨帧按分数排序，才能得到 0.9、0.8、0.7 的顺序。
    """
    return [
        (np.array([GT_A], float), np.array([False]), np.array([GT_A, FAR], float), np.array([0.9, 0.8])),
        (np.array([GT_B], float), np.array([False]), np.array([GT_B], float), np.array([0.7])),
    ]


def test_ap_hand_computed():
    # 逐个放进检测（按分数降序），累计 TP / FP：
    #   0.9 TP：tp=1, fp=0 → precision 1,   recall 1/2
    #   0.8 FP：tp=1, fp=1 → precision 1/2, recall 1/2
    #   0.7 TP：tp=2, fp=1 → precision 2/3, recall 1
    # 包络（从右往左取最大）：[1, 2/3, 2/3]
    # 101 个 recall 点：r = 0.00 … 0.50 共 51 个点，第一个 recall ≥ r 的位置是 0 → 取 1
    #                   r = 0.51 … 1.00 共 50 个点，第一个 recall ≥ r 的位置是 2 → 取 2/3
    # AP = (51·1 + 50·(2/3)) / 101 ≈ 0.8350
    expected = (51 * 1 + 50 * (2 / 3)) / 101
    matches = [M.match_frame(g, ig, d, s, iou_thr=0.5) for (g, ig, d, s) in _two_frame_example()]
    curve = M.accumulate(matches)
    np.testing.assert_allclose(curve.scores, [0.9, 0.8, 0.7])
    np.testing.assert_allclose(curve.precision, [1, 1 / 2, 2 / 3])   # 分母里的 eps 只影响第 16 位
    np.testing.assert_allclose(curve.recall, [1 / 2, 1 / 2, 1])
    assert curve.num_gt == 2
    assert M.average_precision(curve.precision, curve.recall, curve.num_gt) == pytest.approx(expected)
    # 所有检测都与真值完全重合，所以 10 个 IoU 阈值的 AP 都一样
    res = M.coco_ap(_two_frame_example())
    np.testing.assert_allclose(res["AP_per_iou"], expected)
    assert res["AP"] == pytest.approx(expected)
    assert res["AP50"] == pytest.approx(expected) and res["AP75"] == pytest.approx(expected)
    assert res["num_gt"] == 2 and res["num_det"] == 3


def test_ap_perfect_and_all_wrong():
    gts = np.array([GT_A, GT_B], float)
    # 全对：precision 恒为 1（差一个 eps），recall 到 1 → AP = 1
    perfect = [(gts, np.zeros(2, bool), gts, np.array([0.9, 0.8]))]
    assert M.coco_ap(perfect)["AP"] == pytest.approx(1.0)
    # 全错：一个 TP 都没有，precision 恒为 0 → AP = 0
    wrong = [(gts, np.zeros(2, bool), np.array([FAR], float), np.array([0.9]))]
    assert M.coco_ap(wrong)["AP"] == 0.0
    # 根本没有检测：recall 永远到不了任何 r > 0，r = 0 处也取不到值 → AP = 0
    assert M.coco_ap([(gts, np.zeros(2, bool), EMPTY, np.zeros(0))])["AP"] == 0.0


def test_ap_without_gt_is_nan():
    # 没有（非忽略）真值时 AP 无定义：pycocotools 记 −1，我们返回 nan
    frames = [(np.array([GT_A], float), np.array([True]), np.array([FAR], float), np.array([0.9]))]
    res = M.coco_ap(frames)
    assert res["num_gt"] == 0
    assert math.isnan(res["AP"]) and math.isnan(res["AP50"])


def test_ap_depends_on_iou_threshold():
    # 真值 [0,0,100,100]，检测 [0,0,100,62]：IoU = 6200/10000 = 0.62
    # 10 个阈值里 0.50、0.55、0.60 能配上（AP = 1），其余 7 个配不上（AP = 0）→ AP = 3/10
    frames = [(np.array([[0, 0, 100, 100]], float), np.array([False]),
               np.array([[0, 0, 100, 62]], float), np.array([0.9]))]
    res = M.coco_ap(frames)
    np.testing.assert_allclose(res["AP_per_iou"], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0], atol=1e-12)
    assert res["AP50"] == pytest.approx(1.0) and res["AP75"] == 0.0
    assert res["AP"] == pytest.approx(0.3)


def test_ignored_detections_leave_pr_curve():
    # 和手算例子相同，再加一个落在忽略真值上的高分检测（0.95）：它既不是 TP 也不是 FP，AP 不变
    frames = _two_frame_example()
    g, ig, d, s = frames[0]
    ign = [200, 200, 220, 220]
    frames[0] = (np.vstack([g, [ign]]), np.append(ig, True), np.vstack([d, [ign]]), np.append(s, 0.95))
    expected = (51 * 1 + 50 * (2 / 3)) / 101
    res = M.coco_ap(frames)
    assert res["num_gt"] == 2 and res["num_det"] == 4
    assert res["AP"] == pytest.approx(expected)


# --------------------------------------------------------------------------
# 工作点
# --------------------------------------------------------------------------
def test_operating_point_filters_low_scores():
    # 一个真值；高分检测 0.9 命中它，低分检测 0.2 打在空处
    gt = [[0, 0, 10, 10]]
    det = [[0, 0, 10, 10], FAR]
    scores = [0.9, 0.2]
    # 不过滤（相当于阈值 0）：低分检测是 FP，算 1 个幻觉
    op0 = M.operating_point(gt, [False], det, scores, score_thr=0.0)
    np.testing.assert_array_equal(op0.gt_survived, [True])
    assert op0.num_hallucinated == 1
    # 阈值 0.5：低分 FP 被过滤掉，真值存活，幻觉 0
    op = M.operating_point(gt, [False], det, scores, score_thr=0.5)
    np.testing.assert_array_equal(op.gt_survived, [True])
    assert op.num_hallucinated == 0


def test_operating_point_gt_matched_only_by_low_score_is_lost():
    # 真值只被一个 0.3 分的检测命中。AP 配对里它算"配上了"，但阈值 0.5 时检测器根本不输出这个框，
    # 所以在工作点上它没有存活——这正是要先过滤再配对的原因
    gt = [[0, 0, 10, 10]]
    assert M.match_frame(gt, [False], gt, [0.3], iou_thr=0.5).gt_det[0] == 0
    op = M.operating_point(gt, [False], gt, [0.3], score_thr=0.5)
    np.testing.assert_array_equal(op.gt_survived, [False])
    assert op.num_hallucinated == 0
    # 分数恰好等于阈值算保留（≥）
    assert M.operating_point(gt, [False], gt, [0.5], score_thr=0.5).gt_survived[0]


def test_operating_point_ignored_gt_is_not_hallucination():
    # 检测落在忽略真值上：不是幻觉；忽略真值自己的"存活"照实填写
    op = M.operating_point([[0, 0, 10, 10]], [True], [[0, 0, 10, 10]], [0.9], score_thr=0.5)
    assert op.num_hallucinated == 0
    np.testing.assert_array_equal(op.gt_survived, [True])


# --------------------------------------------------------------------------
# 分桶比例
# --------------------------------------------------------------------------
def test_binned_rates():
    # 桶：[0,10)、[10,20)、[20,30)、[30,inf)
    values = [5, 15, 10, 45, 35, 60, -1, np.nan]
    flags = [True, False, True, True, True, False, True, True]
    out = M.binned_rates(values, flags, [0, 10, 20, 30, np.inf])
    np.testing.assert_array_equal(out["lo"], [0, 10, 20, 30])
    np.testing.assert_array_equal(out["hi"], [10, 20, 30, np.inf])
    # 5 → 桶 0；15 和 10 → 桶 1（左闭：10 属于 [10,20)）；桶 2 空；45、35、60 → 桶 3
    # −1 在所有桶左边、nan 无法比较，都不计入
    np.testing.assert_array_equal(out["n"], [1, 2, 0, 3])
    np.testing.assert_array_equal(out["k"], [1, 1, 0, 2])
    np.testing.assert_allclose(out["rate"], [1.0, 0.5, np.nan, 2 / 3])   # 空桶是 nan


def test_binned_rates_right_edge_is_open():
    # 恰好等于最后一个有限右边界的值不属于最后一桶
    out = M.binned_rates([10.0], [True], [0, 10])
    np.testing.assert_array_equal(out["n"], [0])


# --------------------------------------------------------------------------
# 掉帧段
# --------------------------------------------------------------------------
def test_dropout_runs():
    T, F = True, False
    # 帧：  T T F F T F T F F F
    # 中间掉帧：第 2–3 帧（长 2）、第 5 帧（长 1）；结尾 3 帧没检出
    assert M.dropout_runs([T, T, F, F, T, F, T, F, F, F]) == {"internal": [2, 1], "leading": 0, "trailing": 3}
    # 开头 2 帧没检出（目标刚进入视野），之后一直在
    assert M.dropout_runs([F, F, T, T]) == {"internal": [], "leading": 2, "trailing": 0}
    # 全程没检出：整段算 leading，不重复算 trailing
    assert M.dropout_runs([F, F, F, F]) == {"internal": [], "leading": 4, "trailing": 0}
    assert M.dropout_runs([T, T, T]) == {"internal": [], "leading": 0, "trailing": 0}
    assert M.dropout_runs([]) == {"internal": [], "leading": 0, "trailing": 0}


# --------------------------------------------------------------------------
# 按视频 bootstrap
# --------------------------------------------------------------------------
def test_bootstrap_degenerate_when_all_groups_agree():
    # 三段视频的存活率都是 1/2：无论怎么抽，Σ分子/Σ分母 都是 1/2，区间退化成一个点
    assert M.bootstrap_ratio_ci([1, 2, 3], [2, 4, 6]) == (0.5, 0.5, 0.5)


def test_bootstrap_point_is_pooled_ratio_and_reproducible():
    # 点估计是合并比值 Σ分子/Σ分母 = 20/28 ≈ 0.714，
    # 不是各视频比值的平均 (0/1 + 9/9 + 4/8 + 7/10)/4 = 0.55
    num, den = [0, 9, 4, 7], [1, 9, 8, 10]
    point, lo, hi = M.bootstrap_ratio_ci(num, den, seed=0)
    assert point == pytest.approx(20 / 28)
    assert lo <= point <= hi and lo < hi
    # 固定 seed 可复现
    assert M.bootstrap_ratio_ci(num, den, seed=0) == (point, lo, hi)


def test_bootstrap_no_denominator_is_nan():
    assert all(math.isnan(x) for x in M.bootstrap_ratio_ci([0, 0], [0, 0]))


# --------------------------------------------------------------------------
# 与 pycocotools 交叉校验
# --------------------------------------------------------------------------
# 只覆盖"没有忽略真值"的情形。原因：pycocotools 的 _prepare 会用 iscrowd 覆盖真值的 ignore 字段，
# 忽略真值只能用 crowd 表示；而 crowd 真值的 IoU 是 交集/检测框面积，不是普通 IoU，
# 和我们的忽略规则（普通 IoU + 可重复配对）不是同一个东西。忽略真值的规则由上面的手算测试覆盖。
CATS = {1: "vehicle", 2: "person"}


def _random_frames(rng, n_frames):
    """随机生成 {类别: [每帧 (gt, ignore, det, score)]}。

    - 坐标取整数：两边算出的 IoU 都是精确的"整数/整数"，不会因为 x+w 与 x2 的舍入差异让配对分叉；
      也会自然出现 IoU 恰好等于阈值的情形。
    - 一部分检测是真值的抖动版（能配上），一部分是随机框（多半是 FP）；偶尔复制一个真值，制造 IoU 平局。
    - 分数取一位小数，帧内、跨帧都有大量平局，用来检验稳定排序。
    - 有的帧没有真值、有的帧没有检测、有的两者都没有。
    """
    frames = {c: [] for c in CATS}
    for _ in range(n_frames):
        for c in CATS:
            n_gt = int(rng.integers(0, 6))
            xy = rng.integers(0, 1100, size=(n_gt, 2))
            wh = rng.integers(4, 180, size=(n_gt, 2))
            gt = np.hstack([xy, xy + wh]).astype(float)
            if n_gt and rng.random() < 0.3:
                gt = np.vstack([gt, gt[:1]])              # 重复真值 → IoU 平局
            dets = []
            for g in gt:
                if rng.random() < 0.7:
                    dets.append(g + rng.integers(-12, 13, size=4))
            for _ in range(int(rng.integers(0, 4))):
                p = rng.integers(0, 1100, size=2)
                dets.append(np.concatenate([p, p + rng.integers(4, 180, size=2)]))
            det = np.array(dets, float).reshape(-1, 4)
            det[:, 2] = np.maximum(det[:, 2], det[:, 0] + 1)   # 抖动后保证宽高为正
            det[:, 3] = np.maximum(det[:, 3], det[:, 1] + 1)
            order = rng.permutation(len(det))                  # 打乱输入顺序
            det = det[order]
            score = rng.integers(1, 10, size=len(det)) / 10.0
            frames[c].append((gt, np.zeros(len(gt), bool), det, score))
    return frames


def _run_cocoeval(frames):
    """把同样的数据喂给 COCOeval（bbox，areaRng all，maxDets 100），返回评估器。"""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    n_frames = len(frames[1])
    images = [{"id": f + 1, "width": 1280, "height": 720} for f in range(n_frames)]
    gt_anns, dt_anns = [], []
    gt_key, dt_key = {}, {}   # COCO 注释 id → (类别, 帧, 原始下标)，用来比对逐帧配对
    for f in range(n_frames):
        for c in CATS:
            gt, _, det, score = frames[c][f]
            for i, b in enumerate(gt):
                ann_id = len(gt_anns) + 1          # id 必须从 1 开始：pycocotools 用 0 表示"没配上"
                w, h = b[2] - b[0], b[3] - b[1]
                gt_anns.append({"id": ann_id, "image_id": f + 1, "category_id": c,
                                "bbox": [b[0], b[1], w, h], "area": w * h, "iscrowd": 0})
                gt_key[ann_id] = (c, f, i)
            for j, (b, s) in enumerate(zip(det, score)):
                dt_anns.append({"image_id": f + 1, "category_id": c,
                                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
                dt_key[len(dt_anns)] = (c, f, j)   # loadRes 按列表顺序给 id = 下标 + 1
    with contextlib.redirect_stdout(io.StringIO()):    # pycocotools 会往 stdout 打很多进度信息
        coco_gt = COCO()
        coco_gt.dataset = {"images": images, "annotations": gt_anns,
                           "categories": [{"id": c, "name": n} for c, n in CATS.items()]}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt_anns)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
    return ev, gt_key, dt_key


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_pycocotools(seed):
    pytest.importorskip("pycocotools")
    rng = np.random.default_rng(seed)
    frames = _random_frames(rng, n_frames=40)
    ev, gt_key, dt_key = _run_cocoeval(frames)
    p = ev.params
    np.testing.assert_array_equal(p.iouThrs, M.COCO_IOU_THRS)    # 阈值逐位相同
    np.testing.assert_array_equal(p.recThrs, M.COCO_REC_THRS)
    a_all = p.areaRngLbl.index("all")
    m_100 = p.maxDets.index(100)

    # 1) 每个类别、每个 IoU 阈值的 AP
    for k, c in enumerate(p.catIds):
        ours = M.coco_ap(frames[c])
        for t in range(len(p.iouThrs)):
            q = ev.eval["precision"][t, :, k, a_all, m_100]
            if np.all(q == -1):                      # pycocotools 用 −1 表示"该类别没有真值"
                assert math.isnan(ours["AP_per_iou"][t])
                continue
            assert abs(ours["AP_per_iou"][t] - q.mean()) < 1e-9

    # 2) 逐帧配对：pycocotools 的 dtMatches / gtMatches 记的是对方的注释 id，换算回原始下标比对
    n_frames = len(frames[1])
    for k, c in enumerate(p.catIds):
        for f in range(n_frames):
            e = ev.evalImgs[k * len(p.areaRng) * n_frames + a_all * n_frames + f]
            gt, ig, det, score = frames[c][f]
            if e is None:                            # 这一帧这个类别既无真值也无检测
                assert len(gt) == 0 and len(det) == 0
                continue
            for t, thr in enumerate(p.iouThrs):
                ours = M.match_frame(gt, ig, det, score, iou_thr=thr)
                np.testing.assert_array_equal(ours.det_index, [dt_key[i][2] for i in e["dtIds"]])
                theirs_det_gt = [gt_key[int(g)][2] if g > 0 else -1 for g in e["dtMatches"][t]]
                np.testing.assert_array_equal(ours.det_gt, theirs_det_gt)
                theirs_gt_det = np.full(len(gt), -1)
                for gid, did in zip(e["gtIds"], e["gtMatches"][t]):
                    theirs_gt_det[gt_key[gid][2]] = dt_key[int(did)][2] if did > 0 else -1
                np.testing.assert_array_equal(ours.gt_det, theirs_gt_det)
