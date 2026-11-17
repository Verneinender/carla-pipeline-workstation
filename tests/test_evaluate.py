"""evaluation/evaluate.py（以及 report.py 里几个不读视频的函数）的单元测试。不读真实数据、不需要服务器。

每个测试用手写的 GtBox 和检测帧，答案手算可得：命中几帧、存活率几分之几、哪几帧丢了。
框都是 100×80 像素：BOX 是真值所在位置，FAR 是画面另一角、与 BOX 不相交（IoU = 0）的位置。
"""
import csv
import math

import numpy as np
import pytest

from evaluation import evaluate as E
from evaluation import report as R
from evaluation.detections import DetFrame
from evaluation.gt import GtBox

CAR, PERSON, BICYCLE = 3, 1, 2      # torchvision 的 COCO 类别 id
BOX = (100.0, 100.0, 200.0, 180.0)
FAR = (900.0, 500.0, 1000.0, 580.0)


def _gt(k, box=BOX, *, track_id=1, category="car", distance=15.0, ignore=False, role="lead"):
    eval_classes = ("person",) if category == "pedestrian" else ("vehicle",)
    return GtBox(video_frame=k, data_frame=100 + k, track_id=track_id, role=role, category=category,
                 eval_classes=eval_classes, box=box, ignore=ignore, ignore_reason="small" if ignore else None,
                 distance_m=distance, box_h_px=box[3] - box[1], visible_px=1000, box_fill=0.5, truncation=0.0)


def _det(k, *dets):
    """一帧检测：dets 是若干 (box, score, coco_label)。"""
    boxes = np.array([d[0] for d in dets], dtype=float).reshape(-1, 4)
    return DetFrame(frame=k, boxes=boxes, scores=np.array([d[1] for d in dets], dtype=float),
                    labels=np.array([d[2] for d in dets], dtype=np.int64))


def _info(name="gen", role="generated", scene="s", variant="clear_noon", combo="edge"):
    if role == "carla":
        return E.VideoInfo(name=name, role=role, scene=scene)
    return E.VideoInfo(name=name, role=role, scene=scene, variant=variant, combo=combo, job=f"{scene}__{variant}")


def _video(hits, *, info=None, extra=None, n=None):
    """n 帧（默认 len(hits)）、每帧 1 辆车在 BOX；hits[k] 为真的帧有一个 0.9 分的车检测正好框住它。

    extra：{k: [(box, score, label), ...]} 追加到第 k 帧的检测。
    """
    n = len(hits) if n is None else n
    extra = extra or {}
    gts = [[_gt(k)] for k in range(n)]
    dets = [_det(k, *(([(BOX, 0.9, CAR)] if hits[k] else []) + list(extra.get(k, [])))) for k in range(n)]
    return E.evaluate_video(info or _info(), gts, dets)


# ----------------------------------------------------------- 一段视频 ----


def test_survival_two_of_three_frames():
    # 3 帧各 1 辆车，第 0、2 帧被 0.9 分检测完全框住，第 1 帧没检测 → 存活 2/3
    r = _video([True, False, True])
    v = r.classes["vehicle"]
    assert (v.num_gt, v.num_survived, v.num_hallucinated) == (3, 2, 0)
    assert v.survival_rate == pytest.approx(2 / 3)
    assert [o.survived for o in v.outcomes] == [True, False, True]
    assert [o.data_frame for o in v.outcomes] == [100, 101, 102]
    # 明细：配上的检测分数和 IoU（完全重合 → 1）；没配上是 nan
    assert v.outcomes[0].det_score == 0.9 and v.outcomes[0].det_iou == 1.0
    assert math.isnan(v.outcomes[1].det_score) and math.isnan(v.outcomes[1].det_iou)
    # 掉帧：检出、丢、检出 → 中间一段长 1 的闪烁
    (t,) = v.tracks
    assert (t.track_id, t.frames, t.internal, t.leading, t.trailing) == (1, (0, 1, 2), (1,), 0, 0)
    # 距离 15 m 全落在 [10,20) 桶
    np.testing.assert_array_equal(v.by_distance["n"], [0, 3, 0, 0])
    np.testing.assert_array_equal(v.by_distance["k"], [0, 2, 0, 0])
    # AP50：两个检测都是 TP、precision = 1，recall 最高 2/3。101 个 recall 点里 r ≤ 2/3 的是 0.00…0.66，
    # 共 67 个，取值 1；其余 34 个达不到，记 0 → AP50 = 67/101
    assert v.ap50 == pytest.approx(67 / 101)


def test_low_score_hit_does_not_survive_but_counts_for_ap():
    # 一个 0.4 分的检测正好框住真值：阈值 0.5 下检测器"没输出"它 → 不存活；也不算幻觉（被阈值挡掉了）
    gts = [[_gt(0)]]
    dets = [_det(0, (BOX, 0.4, CAR))]
    v = E.evaluate_video(_info(), gts, dets).classes["vehicle"]
    assert v.num_survived == 0 and v.num_hallucinated == 0 and v.op_dets == []
    # AP 扫遍所有分数，不看工作点：唯一的检测是 TP → AP50 = 1
    assert v.ap50 == pytest.approx(1.0)
    # 阈值降到 0.3 就存活
    low = E.evaluate_video(_info(), gts, dets, E.EvalConfig(score_thr=0.3)).classes["vehicle"]
    assert low.num_survived == 1


def test_unmatched_high_score_detection_is_hallucination():
    # 真值只有 BOX 一辆车。检测：BOX 0.9 车（TP）、FAR 0.9 车（幻觉）、FAR 0.3 车（低于阈值，不算）、
    # FAR 0.9 行人（person 类的幻觉，不算到 vehicle 头上）、FAR 0.9 自行车（COCO 两轮车类别丢弃，哪类都不算）
    dets = [_det(0, (BOX, 0.9, CAR), (FAR, 0.9, CAR), (FAR, 0.3, CAR), (FAR, 0.9, PERSON), (FAR, 0.9, BICYCLE))]
    r = E.evaluate_video(_info(), [[_gt(0)]], dets)
    veh, per = r.classes["vehicle"], r.classes["person"]
    assert veh.num_survived == 1 and veh.num_hallucinated == 1
    np.testing.assert_array_equal(veh.halluc_by_frame, [1])
    # 工作点上的检测（分数相同按输入顺序）：BOX 是 TP（配 track 1），FAR 是 FP
    assert [(d.box, d.status, d.track_id) for d in veh.op_dets] == [(BOX, "TP", 1), (FAR, "FP", None)]
    assert per.num_gt == 0 and per.num_hallucinated == 1
    assert per.halluc_per_frame == 1.0


def test_class_without_gt_has_nan_ap_and_no_error():
    # 只有车的视频：person 类没有真值 → AP、存活率都是 nan（无定义，不是 0），幻觉 0
    per = _video([True, True]).classes["person"]
    assert per.num_gt == 0
    assert math.isnan(per.ap) and math.isnan(per.ap50) and math.isnan(per.ap75)
    assert math.isnan(per.survival_rate)
    assert per.num_hallucinated == 0 and per.tracks == []


def test_ignored_gt_is_neither_counted_nor_hallucination():
    # 一个忽略真值（太小）上有 0.9 分的检测：不计入真值数，检测状态是 ignored、不算幻觉
    r = E.evaluate_video(_info(), [[_gt(0, ignore=True)]], [_det(0, (BOX, 0.9, CAR))])
    v = r.classes["vehicle"]
    assert (v.num_gt, v.num_ignored, v.num_hallucinated) == (0, 1, 0)
    assert [d.status for d in v.op_dets] == ["ignored"]
    assert v.outcomes == []


def test_frame_count_mismatch_raises():
    with pytest.raises(ValueError, match="帧数不一致"):
        E.evaluate_video(_info(), [[_gt(0)], [_gt(1)]], [_det(0)])


# ----------------------------------------------------------- 分组 ----


def test_group_survival_is_pooled_with_video_bootstrap():
    # 同组（clear_noon/edge）两段视频，各 3 帧：A 存活 3/3，B 存活 1/3 → 组存活 (3 + 1)/(3 + 3) = 4/6
    a = _video([True, True, True], info=_info("a", scene="s1"))
    b = _video([True, False, False], info=_info("b", scene="s2"))
    carla = _video([True, True, True], info=_info("carla__s1", role="carla", scene="s1"))
    groups = E.aggregate_groups([b, carla, a])
    assert [(g.group, g.eval_class) for g in groups] == [
        (E.CARLA_GROUP, "vehicle"), (E.CARLA_GROUP, "person"),
        ("clear_noon/edge", "vehicle"), ("clear_noon/edge", "person")]
    g = groups[2].stats
    assert g.videos == ("a", "b") and g.n_videos == 2 and g.n_videos_gt == 2
    assert (g.num_gt, g.num_survived) == (6, 4)
    assert g.survival_rate == pytest.approx(4 / 6)
    # 按视频重采样只有三种结果：AA → 1、AB → 4/6、BB → 1/3，AA 和 BB 各占 1/4（远超 2.5%）
    # → 95% 区间的两端正好是 1/3 和 1
    assert g.survival_ci == pytest.approx((1 / 3, 1.0))
    # 组里只有 1 段视频（carla）：区间退化成点；CARLA 全部场景那组没有"同场景对照"
    assert groups[0].stats.n_videos_gt == 1 and groups[0].stats.survival_ci == (1.0, 1.0)
    assert groups[0].matched is None
    # person 类没有真值：nan，n_videos_gt = 0
    p = groups[3].stats
    assert p.n_videos_gt == 0 and math.isnan(p.survival_rate) and math.isnan(p.ap)


def test_group_ap_is_pooled_not_mean_of_videos():
    # 视频 A：一辆车，0.9 分正好框住 → AP50 = 1
    # 视频 B：一辆车，0.95 分打在 FAR（FP）、0.6 分框住（TP）→ 排序 FP、TP：precision 0, 1/2；recall 0, 1
    #         包络处处 1/2 → AP50 = 1/2
    # 合并后按分数排：B 的 FP 0.95、A 的 TP 0.9、B 的 TP 0.6 → precision 0, 1/2, 2/3；recall 0, 1/2, 1
    #         包络处处 2/3 → AP50 = 2/3，不是两段视频 AP 的平均 0.75
    a = E.evaluate_video(_info("a"), [[_gt(0)]], [_det(0, (BOX, 0.9, CAR))])
    b = E.evaluate_video(_info("b"), [[_gt(0)]], [_det(0, (FAR, 0.95, CAR), (BOX, 0.6, CAR))])
    assert a.classes["vehicle"].ap50 == pytest.approx(1.0)
    assert b.classes["vehicle"].ap50 == pytest.approx(0.5)
    (g,) = [g for g in E.aggregate_groups([a, b]) if g.eval_class == "vehicle"]
    assert g.stats.ap50 == pytest.approx(2 / 3)


def _vehicle_group(groups, label="clear_noon/edge"):
    (g,) = [g for g in groups if g.group == label and g.eval_class == "vehicle"]
    return g


def test_matched_reference_uses_only_scenes_in_the_group():
    # CARLA 原视频有两个场景：A 存活 3/3，B 存活 1/3（全部场景合起来是 4/6）。
    # 生成组只含场景 A 的一段视频，存活 2/3。
    # 同场景对照只取 A 的 carla 视频 → 3/3（不是 4/6），Δ存活率 = 2/3 − 1 = −1/3。
    # 若错拿全部场景比，Δ 会是 2/3 − 4/6 = 0，生成造成的退化被场景构成完全掩盖。
    carla_a = _video([True, True, True], info=_info("carla__A", role="carla", scene="A"))
    carla_b = _video([True, False, False], info=_info("carla__B", role="carla", scene="B"))
    gen_a = _video([True, False, True], info=_info("A__clear_noon__edge", scene="A"))
    groups = E.aggregate_groups([carla_a, carla_b, gen_a])
    all_scenes = [g for g in groups if g.group == E.CARLA_GROUP and g.eval_class == "vehicle"][0]
    assert all_scenes.stats.survival_rate == pytest.approx(4 / 6)
    m = _vehicle_group(groups).matched
    assert m.scenes == ("A",) and m.missing_scenes == ()
    assert m.carla.videos == ("carla__A",)
    assert m.carla.survival_rate == pytest.approx(1.0)
    assert m.generated.survival_rate == pytest.approx(2 / 3)
    assert m.delta_survival == pytest.approx(-1 / 3)
    # 两边都没有幻觉、AP50：对照 1（全部检出），生成 67/101（见 test_survival_two_of_three_frames）
    assert m.delta_halluc_per_frame == 0.0
    assert m.delta_ap50 == pytest.approx(67 / 101 - 1.0)


def test_matched_reference_skips_scene_without_carla():
    # 生成组含场景 A（2/3）和 C（3/3），但只有 A 有 carla 检测结果（3/3）。
    # 组本身照常：(2 + 3)/6 = 5/6。对照只比有 carla 的场景：生成一侧只取 A 的视频 2/3，对照 3/3 → Δ = −1/3
    carla_a = _video([True, True, True], info=_info("carla__A", role="carla", scene="A"))
    gen_a = _video([True, False, True], info=_info("A__clear_noon__edge", scene="A"))
    gen_c = _video([True, True, True], info=_info("C__clear_noon__edge", scene="C"))
    g = _vehicle_group(E.aggregate_groups([carla_a, gen_a, gen_c]))
    assert g.stats.survival_rate == pytest.approx(5 / 6) and g.stats.n_videos == 2
    m = g.matched
    assert m.scenes == ("A",) and m.missing_scenes == ("C",)
    assert m.generated.videos == ("A__clear_noon__edge",)
    assert m.delta_survival == pytest.approx(2 / 3 - 1.0)
    # 一个 carla 都没有：没有对照，Δ 是 nan，组本身的数字不受影响
    g2 = _vehicle_group(E.aggregate_groups([gen_a, gen_c]))
    assert not g2.matched.has_reference and g2.matched.missing_scenes == ("A", "C")
    assert math.isnan(g2.matched.delta_survival) and g2.matched.carla.n_videos == 0
    assert g2.stats.survival_rate == pytest.approx(5 / 6)


# ----------------------------------------------------------- 配对比较 ----


def test_paired_comparison_lists_lost_extra_and_recovered_frames():
    # 同一场景、4 帧、每帧 1 辆车。
    # carla 原视频：第 0 帧漏检，1–3 帧检出                 → 存活 3/4
    # 生成视频：  第 0、2 帧检出，1、3 帧丢失；第 3 帧多一个幻觉 → 存活 2/4，幻觉 1（每帧 1/4）
    # 丢失帧（原视频检出、生成后丢失）= 1、3；恢复帧（原视频漏、生成后检出）= 0；多出幻觉帧 = 3
    carla = _video([False, True, True, True], info=_info("carla__s", role="carla", scene="s"))
    gen = _video([True, False, True, False], info=_info("s__clear_noon__edge", scene="s"),
                 extra={3: [(FAR, 0.8, CAR)]})
    rows = E.compare_pairs([gen, carla])
    veh = [p for p in rows if p.eval_class == "vehicle"][0]
    assert veh.reference == "carla__s"
    assert veh.lost_frames == (1, 3)
    assert veh.recovered_frames == (0,)
    assert veh.extra_halluc_frames == (3,)
    assert veh.d_survival == pytest.approx(2 / 4 - 3 / 4)
    assert veh.d_halluc_pf == pytest.approx(1 / 4)


def test_paired_without_reference_is_marked():
    gen = _video([True], info=_info("other__clear_noon__edge", scene="other"))
    rows = E.compare_pairs([gen])
    assert len(rows) == 2 and all(not p.has_reference for p in rows)
    assert math.isnan(rows[0].d_survival) and rows[0].lost_frames == ()
    assert R.paired_rows(rows)[0]["reference"] == "无对照"


def test_paired_rejects_different_gt():
    # 原视频 3 帧、生成视频 2 帧：真值对不上，不能逐帧比较
    carla = _video([True, True, True], info=_info("carla__s", role="carla", scene="s"))
    gen = _video([True, True], info=_info("g", scene="s"))
    with pytest.raises(ValueError):
        E.compare_pairs([gen, carla])


# ----------------------------------------------------------- 失败样例挑选 ----


def test_select_failures_reserves_slots_for_new_hallucinations():
    # 10 帧：原视频全检出；生成视频偶数帧丢失（0 2 4 6 8），第 5 帧多一个新增幻觉（原视频 FAR 处什么都没有）；
    # 第 7 帧两边都在 FAR 有 0.9 分误报 → persistent，不占名额。最多 4 帧：
    # 新增幻觉只有 1 帧 → 占 1 个名额；丢失占 3 个，从 5 个丢失帧里均匀挑：下标 linspace(0, 4, 3) = 0, 2, 4 → 帧 0、4、8
    carla = _video([True] * 10, info=_info("carla__s", role="carla", scene="s"), extra={7: [(FAR, 0.9, CAR)]})
    gen = _video([k % 2 == 1 for k in range(10)], info=_info("g", scene="s"),
                 extra={5: [(FAR, 0.8, CAR)], 7: [(FAR, 0.9, CAR)]})
    picked = E.select_failures(gen, carla, max_frames=4)
    assert [(f.video_frame, f.kind) for f in picked] == [
        (0, E.KIND_LOST), (4, E.KIND_LOST), (5, E.KIND_NEW_HALLUCINATION), (8, E.KIND_LOST)]
    assert picked[0].reasons[0].startswith("lost vehicle t1 15.0m")
    assert picked[2].reasons == ("new halluc vehicle 0.80 (carla 0.00)",)
    # 没有对照时（carla 自己）：全检出，只有第 7 帧的误报 → 只挑第 7 帧，种类是普通幻觉
    assert [(f.video_frame, f.kind) for f in E.select_failures(carla, None, max_frames=4)] == [
        (7, E.KIND_HALLUCINATION)]


# ----------------------------------------------------------- 幻觉来源 ----


def test_split_hallucinations_new_persistent_removed():
    # 一帧、没有真值，所以工作点上（分数 ≥ 0.5）的检测全是误报。默认 ref_score = 0.25、ref_iou = 0.3。
    # 生成视频的三个车误报（0.9 分，都是 100×100）：
    #   G1 [0,0,100,100]：原视频有 0.3 分的车 [0,0,100,50]，IoU = 5000/10000 = 0.5 ≥ 0.3、0.3 ≥ 0.25 → persistent
    #   G2 [200,0,300,100]：原视频同一位置只有 0.2 分的车，低于 ref_score → new
    #   G3 [400,0,500,100]：原视频同一位置是 0.9 分的"人"，类别不同 → new
    # 原视频的两个误报（工作点上）：
    #   R1 车 0.8 [600,0,700,100]：生成视频同一位置有 0.4 分的车（没过工作点，但 ≥ ref_score）→ 还在，不算 removed
    #   R2 人 0.9 [400,0,500,100]（就是 G3 处的那个"人"）：生成视频那里没有人 → removed
    g1, g2, g3, r1 = (0, 0, 100, 100), (200, 0, 300, 100), (400, 0, 500, 100), (600, 0, 700, 100)
    carla_det = _det(0, ((0, 0, 100, 50), 0.3, CAR), (g2, 0.2, CAR), (g3, 0.9, PERSON), (r1, 0.8, CAR))
    gen_det = _det(0, (g1, 0.9, CAR), (g2, 0.9, CAR), (g3, 0.9, CAR), (r1, 0.4, CAR))
    carla = E.evaluate_video(_info("carla__s", role="carla", scene="s"), [[]], [carla_det])
    gen = E.evaluate_video(_info("g", scene="s"), [[]], [gen_det])

    veh, veh_gen_fps, veh_ref_fps = E.split_hallucinations(gen, carla, "vehicle")
    assert [(f.det.box, f.origin, f.other_score) for f in veh_gen_fps] == [
        (g1, E.ORIGIN_PERSISTENT, 0.3), (g2, E.ORIGIN_NEW, 0.2), (g3, E.ORIGIN_NEW, 0.0)]
    assert [(f.det.box, f.origin) for f in veh_ref_fps] == [(r1, E.ORIGIN_KEPT)]
    assert (veh.num_new, veh.num_persistent, veh.num_removed) == (2, 1, 0)
    assert veh.new_box_h_median_px == 100.0 and veh.new_frames == (0,)

    per, _, per_ref_fps = E.split_hallucinations(gen, carla, "person")
    assert [(f.det.box, f.origin) for f in per_ref_fps] == [(g3, E.ORIGIN_REMOVED)]
    assert (per.num_new, per.num_persistent, per.num_removed) == (0, 0, 1)
    assert per.removed_frames == (0,) and math.isnan(per.new_box_h_median_px)

    # 配对结果与分组合计带着同样的数（1 帧，所以每帧数 = 个数）
    (p_veh,) = [p for p in E.compare_pairs([gen, carla]) if p.eval_class == "vehicle"]
    assert p_veh.split.new_per_frame == 2.0 and p_veh.split.removed_per_frame == 0.0
    (g_per,) = [g for g in E.aggregate_groups([gen, carla]) if g.group != E.CARLA_GROUP and g.eval_class == "person"]
    assert g_per.matched.split.removed_per_frame == 1.0


def test_split_hallucinations_rejects_high_inference_threshold():
    # 检测文件只保留了 ≥ 0.3 的框，比 ref_score 0.25 高：0.25–0.3 的苗头看不到，判断会偏向"新增"，必须报错
    info = E.VideoInfo(name="carla__s", role="carla", scene="s", det_score_thresh=0.3)
    carla = E.evaluate_video(info, [[]], [_det(0)])
    gen = E.evaluate_video(_info("g", scene="s"), [[]], [_det(0)])
    with pytest.raises(ValueError, match="ref_score"):
        E.split_hallucinations(gen, carla, "vehicle")


# ----------------------------------------------------------- report 的纯函数 ----


def test_scaled_rect_continuous_to_inclusive_pixels():
    # 连续坐标 [100, 300) 缩小一半是 [50, 150)，覆盖第 50…149 列；cv2.rectangle 的角点含端点 → (149, …)
    assert R.scaled_rect((100, 50, 300, 250), 0.5) == ((50, 25), (149, 124))


def test_draw_panel_puts_gt_box_where_expected():
    # 黑图上画一个真值框 [200, 100, 400, 300)，缩到 640 宽（scale 0.5）→ 左边线在第 100 列、上边线在第 50 行
    frame = np.zeros((720, 1280, 3), np.uint8)
    tile = R.draw_panel(frame, [_gt(0, (200.0, 100.0, 400.0, 300.0))], [], 1280, 720, "x")
    assert tile.shape == (360, 640, 3)
    assert tuple(tile[100, 100]) == R.COLOR_GT          # 左边线中点
    assert tuple(tile[50, 150]) == R.COLOR_GT           # 上边线中点
    assert tuple(tile[100, 150]) == (0, 0, 0)           # 框内部不涂色


def test_write_report_without_videos(tmp_path):
    carla = _video([False, True, True, True], info=_info("carla__s", role="carla", scene="s"))
    gen = _video([True, False, True, False], info=_info("s__clear_noon__edge", scene="s"),
                 extra={3: [(FAR, 0.8, CAR)]})
    results = [carla, gen]
    summary = R.write_report(str(tmp_path), results, E.aggregate_groups(results), E.compare_pairs(results),
                             E.EvalConfig(), videos_dir=None, max_failures=0, sizes={})
    for name in ("per_video.csv", "groups.csv", "paired.csv", "gt_detail.csv", "summary.md",
                 "survival_by_distance.png"):
        assert (tmp_path / name).exists(), name
    with open(tmp_path / "paired.csv", encoding="utf-8-sig") as f:
        veh = [row for row in csv.DictReader(f) if row["class"] == "vehicle"][0]
    assert (veh["lost_frames"], veh["extra_halluc_frames"], veh["recovered_frames"]) == ("1 3", "3", "0")
    with open(tmp_path / "gt_detail.csv", encoding="utf-8-sig") as f:
        assert len(list(csv.DictReader(f))) == 8        # 两段视频 × 4 个真值
    with open(tmp_path / "groups.csv", encoding="utf-8-sig") as f:
        rows = {(r["group"], r["class"]): r for r in csv.DictReader(f)}
    gen = rows[("clear_noon/edge", "vehicle")]
    # 同场景对照 = carla__s（3/4），生成 2/4 → Δ = −0.25；每帧幻觉 0 → 1/4
    assert (gen["matched_scenes"], gen["missing_scenes"]) == ("s", "")
    assert (gen["matched_carla_survival"], gen["delta_survival"], gen["delta_halluc_per_frame"]) == \
        ("0.7500", "-0.2500", "0.2500")
    carla_row = rows[(E.CARLA_GROUP, "vehicle")]
    assert carla_row["note"] == E.CARLA_GROUP_NOTE and carla_row["delta_survival"] == ""
    # 第 3 帧的 FAR 误报在原视频同位置没有任何检测 → 新增 1 个，每帧 1/4；没有原视频误报可消失
    assert (veh["num_new"], veh["new_frames"], veh["num_removed"], veh["new_per_frame"]) == ("1", "3", "0", "0.2500")
    assert (gen["new_per_frame"], gen["removed_per_frame"]) == ("0.2500", "0.0000")
    # summary 主表用"新增幻觉/帧"和"消失误报/帧"代替 Δ每帧幻觉；Δ存活率 −0.25 还在
    assert "新增幻觉/帧" in summary and "消失误报/帧" in summary and "Δ每帧幻觉 |" not in summary
    assert "-0.250" in summary
