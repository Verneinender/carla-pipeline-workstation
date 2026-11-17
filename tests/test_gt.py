"""evaluation/gt.py 的单元测试：标签字典 → 评估用真值框。不需要 CARLA 服务器，也不读真实数据。

每个测试用手写的标签字典，答案一眼可见：框高 = y2 − y1，类别按 CARLA_TO_EVAL 归并，阈值两侧各取一个值。
"""
import json
import os

import numpy as np
import pytest

from evaluation import gt as G


def _label(category, bbox, *, visible_px=1000, track_id=1, role="lead", distance=10.0,
           box_fill=0.5, truncation=0.0):
    """一个最小的 labels[*] 条目，只有 gt.py 用到的字段（其余字段见 docs/DATA_FORMAT.md）。"""
    return {"track_id": track_id, "role": role, "category": category, "bbox_visible": bbox,
            "visible_px": visible_px, "distance": distance, "box_fill": box_fill, "truncation": truncation}


def _record(frame, *labels):
    return {"frame": frame, "labels": list(labels)}


# ----------------------------------------------------------- 类别归并 ----


def test_car_maps_to_vehicle():
    rec = _record(17, _label("car", [100.0, 200.0, 300.0, 350.0], distance=12.5))
    (g,) = G.gt_from_record(rec, video_frame=3)
    assert g.eval_classes == ("vehicle",)
    assert (g.video_frame, g.data_frame) == (3, 17)     # k 由调用者给，数据帧号取 record["frame"]
    assert g.box == (100.0, 200.0, 300.0, 350.0)        # 原样保留，不做坐标换算
    assert g.box_h_px == 150.0                          # 350 − 200
    assert g.distance_m == 12.5
    assert not g.ignore and g.ignore_reason is None


@pytest.mark.parametrize("category", ["truck", "bus"])
def test_truck_and_bus_map_to_vehicle(category):
    (g,) = G.gt_from_record(_record(0, _label(category, [0, 0, 50, 40])), 0)
    assert g.eval_classes == ("vehicle",)
    assert not g.ignore


def test_pedestrian_maps_to_person():
    (g,) = G.gt_from_record(_record(0, _label("pedestrian", [600, 300, 640, 420], role="walker")), 0)
    assert g.eval_classes == ("person",)
    assert g.role == "walker"
    assert not g.ignore


@pytest.mark.parametrize("category", ["motorcycle", "bicycle"])
def test_two_wheeler_is_ignore_region_in_both_classes(category):
    # 框很大、像素很多，仍然忽略：原因是类别对不上（框含骑手），不是大小
    (g,) = G.gt_from_record(_record(0, _label(category, [100, 100, 300, 400], visible_px=30000)), 0)
    assert g.eval_classes == ("vehicle", "person")
    assert g.ignore and g.ignore_reason == G.REASON_TWO_WHEELER
    for cls in G.EVAL_CLASSES:
        arr = G.frame_arrays([g], cls)
        assert arr.boxes.shape == (1, 4)
        assert arr.ignore.tolist() == [True]


def test_unknown_category_raises():
    with pytest.raises(ValueError, match="tram"):
        G.gt_from_record(_record(0, _label("tram", [0, 0, 10, 20])), 0)


# ----------------------------------------------------------- 忽略规则 ----


def test_box_9px_tall_is_ignored_as_small_10px_is_kept():
    # 默认 min_box_h_px = 10，严格小于才忽略：高 9 px 忽略，高 10 px 保留
    rec = _record(0, _label("car", [10.0, 100.0, 60.0, 109.0], track_id=1),
                  _label("car", [10.0, 200.0, 60.0, 210.0], track_id=2))
    short, ok = G.gt_from_record(rec, 0)
    assert short.box_h_px == 9.0 and short.ignore and short.ignore_reason == G.REASON_SMALL
    assert ok.box_h_px == 10.0 and not ok.ignore


def test_few_visible_pixels_is_ignored():
    # 框高 100 px 足够，但只有 49 个可见像素（被遮挡的碎片）→ 忽略；正好 50 个 → 保留
    rec = _record(0, _label("car", [0, 0, 100, 100], visible_px=49, track_id=1),
                  _label("car", [0, 0, 100, 100], visible_px=50, track_id=2))
    few, ok = G.gt_from_record(rec, 0)
    assert few.ignore and few.ignore_reason == G.REASON_FEW_PIXELS
    assert not ok.ignore


def test_small_takes_precedence_over_few_pixels():
    # 同时满足两条时只记第一条（small）
    (g,) = G.gt_from_record(_record(0, _label("pedestrian", [0, 0, 3, 5], visible_px=12)), 0)
    assert g.ignore_reason == G.REASON_SMALL


def test_custom_rules_change_thresholds():
    rec = _record(0, _label("car", [0, 0, 20, 9], visible_px=40))
    assert G.gt_from_record(rec, 0)[0].ignore                                     # 默认规则：忽略
    loose = G.GtRules(min_box_h_px=0.0, min_visible_px=0)
    assert not G.gt_from_record(rec, 0, loose)[0].ignore                          # 放宽后保留
    strict = G.GtRules(min_box_h_px=5.0, min_visible_px=41)
    assert G.gt_from_record(rec, 0, strict)[0].ignore_reason == G.REASON_FEW_PIXELS


def test_invisible_target_is_not_in_gt():
    # bbox_visible 为 None（视野外或被完全遮挡）：既不是真值，也不是忽略区域
    rec = _record(0, _label("car", None, visible_px=0, track_id=1),
                  _label("pedestrian", [5, 5, 25, 65], track_id=2))
    gts = G.gt_from_record(rec, 0)
    assert [g.track_id for g in gts] == [2]


def test_empty_frame_gives_empty_arrays_with_right_shapes():
    gts = G.gt_from_record(_record(0), 0)
    assert gts == []
    arr = G.frame_arrays(gts, "vehicle")
    assert arr.boxes.shape == (0, 4) and arr.boxes.dtype == np.float64
    assert arr.ignore.shape == (0,) and arr.ignore.dtype == bool
    assert arr.index.shape == (0,)


# ----------------------------------------------------------- frame_arrays ----


def test_frame_arrays_index_maps_back_to_gtbox():
    # 下标 0 车、1 行人、2 摩托（两类都 ignore）、3 小车（ignore）
    rec = _record(5,
                  _label("car", [0, 0, 100, 80], track_id=11),
                  _label("pedestrian", [200, 0, 230, 90], track_id=12),
                  _label("motorcycle", [300, 0, 340, 60], track_id=13),
                  _label("car", [400, 0, 420, 8], track_id=14))
    gts = G.gt_from_record(rec, 0)

    veh = G.frame_arrays(gts, "vehicle")
    assert veh.index.tolist() == [0, 2, 3]
    assert veh.ignore.tolist() == [False, True, True]
    np.testing.assert_array_equal(veh.boxes[0], [0, 0, 100, 80])
    assert [gts[i].track_id for i in veh.index] == [11, 13, 14]

    per = G.frame_arrays(gts, "person")
    assert per.index.tolist() == [1, 2]
    assert per.ignore.tolist() == [False, True]
    assert [gts[i].track_id for i in per.index] == [12, 13]


def test_frame_arrays_rejects_unknown_class_and_mixed_frames():
    a = G.gt_from_record(_record(0, _label("car", [0, 0, 50, 50])), 0)
    b = G.gt_from_record(_record(1, _label("car", [0, 0, 50, 50])), 1)
    with pytest.raises(ValueError, match="bicycle"):
        G.frame_arrays(a, "bicycle")
    with pytest.raises(ValueError, match="同一帧"):
        G.frame_arrays(a + b, "vehicle")


# ----------------------------------------------------------- 文件 I/O ----


def _write_fake_job(tmp_path, *, cam_wh=(1280, 720), video_wh=(1280, 720)):
    """在 tmp_path 下造一段 3 帧的假数据（只有 meta.json 和 labels/）和一个只取第 1、2 帧的 job.json。

    job.json 里的 source.path 故意写成"另一台机器上的路径"，测试 data_root 改写。
    """
    seq = tmp_path / "scn" / "cut_in_0042"
    (seq / "labels").mkdir(parents=True)
    meta = {"format_version": 2, "camera": {"width": cam_wh[0], "height": cam_wh[1]}}
    (seq / "meta.json").write_text(json.dumps(meta))
    for i in range(3):
        rec = _record(i, _label("car", [10.0 * i, 0.0, 10.0 * i + 50, 40.0], track_id=1, distance=20.0 - i))
        (seq / "labels" / f"{i:06d}.json").write_text(json.dumps(rec))
    job = {"job_version": 1, "scene": "cut_in_0042", "variant": "night",
           "source": {"path": "/other/machine/data/scn/cut_in_0042"},
           "window": {"start": 1, "num_frames": 2, "target_track_ids": [1]},
           "frames": {"data_frames": [1, 2]},
           "video": {"width": video_wh[0], "height": video_wh[1], "fps": 20.0}}
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(job))
    return str(job_path), str(tmp_path / "scn")


def test_load_job_and_gt_map_video_frame_to_data_frame(tmp_path):
    job_path, data_root = _write_fake_job(tmp_path)
    job = G.load_job(job_path, data_root=data_root)
    assert job.name == "cut_in_0042__night"
    assert job.source_path == os.path.join(data_root, "cut_in_0042")   # 父目录被替换
    assert job.data_frames == (1, 2)
    assert (job.width, job.height, job.fps) == (1280, 720, 20.0)
    assert job.target_track_ids == (1,)

    per_frame = G.load_job_gt(job)
    assert len(per_frame) == 2
    # 视频第 0 帧 = 数据帧 1（框 x1 = 10），第 1 帧 = 数据帧 2（x1 = 20）
    assert [(g.video_frame, g.data_frame, g.box[0], g.distance_m) for (g,) in per_frame] == \
        [(0, 1, 10.0, 19.0), (1, 2, 20.0, 18.0)]


def test_load_job_gt_reports_missing_data_dir(tmp_path):
    job_path, _ = _write_fake_job(tmp_path)
    job = G.load_job(job_path)            # 不改写：指向不存在的 /other/machine/...
    with pytest.raises(FileNotFoundError, match="data_root"):
        G.load_job_gt(job)


def test_load_job_gt_rejects_resolution_mismatch(tmp_path):
    # 数据是 1280×720、视频却是 960×540：框需要缩放，本模块约定不做换算，必须报错
    job_path, data_root = _write_fake_job(tmp_path, video_wh=(960, 540))
    with pytest.raises(ValueError, match="分辨率"):
        G.load_job_gt(G.load_job(job_path, data_root=data_root))
