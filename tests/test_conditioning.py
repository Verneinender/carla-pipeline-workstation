"""控制视频（conditioning 包）的单元测试。不需要 CARLA 服务器，也不依赖 data/。

每个测试尽量选"手算就知道答案"的情形：深度的端点和几何中点、调色板的往返、合成图上的边缘。
视频相关的测试会真的调用 ffmpeg（imageio-ffmpeg 自带），写到 pytest 的临时目录。
"""
import json
import math
import os

import cv2
import numpy as np
import pytest

from conditioning import controls as C
from conditioning.export import (ControlParams, build_frame_map, compute_controls, export_sequence, plan_frames,
                                 transfer2_5_spec, transfer1_toml)

# ------------------------------------------------------------------ 深度 ----


def test_depth_control_hand_values():
    # near → 255（最亮），far → 0（最暗）；几何中点 √(0.01·1000) = √10 米 → n = 0.5 → 127.5 → 截断成 127
    d = np.array([[0.01, 1000.0, math.sqrt(0.01 * 1000.0), 0.001, 5000.0]])
    g = C.depth_control(d)
    assert g[0, 0] == 255 and g[0, 1] == 0
    assert g[0, 2] in (127, 128)
    # 超出范围的先裁剪：比 near 近的也是 255，比 far 远的（天空）也是 0
    assert g[0, 3] == 255 and g[0, 4] == 0
    # 近处亮、远处暗：单调不增
    ramp = C.depth_control(np.geomspace(0.01, 1000, 1000)[None])
    assert np.all(np.diff(ramp.astype(int)) <= 0)


def test_depth_roundtrip_error_is_half_a_step():
    # 每级相对步长 = (far/near)^(1/255) − 1 ≈ 4.6%；取区间中点反算，相对误差不超过半级（≈ 2.3%）
    step = (1000 / 0.01) ** (1 / 255) - 1
    assert step == pytest.approx(0.0462, abs=1e-3)
    d = np.geomspace(0.02, 900, 5000).astype(np.float32)[None]
    back = C.depth_from_control(C.depth_control(d))
    rel = np.abs(back - d) / d
    assert rel.max() <= step / 2 + 1e-4


# -------------------------------------------------------------- 调色板 ----


def test_palette_matches_tag_names_and_known_colors():
    from capture.classes import TAG_NAMES
    assert C.NUM_TAGS == len(TAG_NAMES) == 29
    # 几个 CityScapes 的标志性颜色（RGB）
    assert tuple(C.CITYSCAPES_PALETTE_RGB[1]) == (128, 64, 128)    # Roads
    assert tuple(C.CITYSCAPES_PALETTE_RGB[14]) == (0, 0, 142)      # Car
    assert tuple(C.CITYSCAPES_PALETTE_RGB[12]) == (220, 20, 60)    # Pedestrians
    assert tuple(C.CITYSCAPES_PALETTE_RGB[10]) == (152, 251, 152)  # Terrain（库里的值，不是 open3d 示例里的）
    # 29 种颜色两两不同
    assert len({tuple(c) for c in C.CITYSCAPES_PALETTE_RGB}) == 29


def test_semantic_roundtrip_and_bgr_order():
    tags = np.arange(29, dtype=np.uint8).reshape(1, 29)
    img = C.semantic_control(tags)
    # 输出是 BGR：Car (R,G,B) = (0,0,142) → 像素 [142, 0, 0]
    assert img[0, 14].tolist() == [142, 0, 0]
    assert np.array_equal(C.semantic_from_control(img), tags)
    # 加一点噪声（模拟压缩），最近颜色仍然还原正确（最近的一对 Bus/Train 相距 20，噪声 ±5 以内不会错）
    noisy = np.clip(img.astype(int) + np.random.default_rng(0).integers(-5, 6, img.shape), 0, 255).astype(np.uint8)
    assert np.array_equal(C.semantic_from_control(noisy), tags)


def test_unknown_tag_becomes_unlabeled():
    img = C.semantic_control(np.array([[200]], dtype=np.uint8))
    assert img.tolist() == [[[0, 0, 0]]] and C.semantic_from_control(img)[0, 0] == 0


# ---------------------------------------------------------------- 实例 ----


def test_track_colors_are_stable_and_distinct():
    a = C.track_colors_bgr(np.arange(0, 100))
    b = C.track_colors_bgr([5, 6, 7])
    assert np.array_equal(a[5:8], b)                           # 同一 track_id 永远同色（与一起计算的其他编号无关）
    # 相邻编号：色相差 ≥ 137°，颜色距离应该很大
    d_adj = np.linalg.norm(a[1:].astype(float) - a[:-1].astype(float), axis=1)
    assert d_adj.min() > 100
    # 都不接近黑色背景（亮度 ≥ 0.7·255）
    assert a.max(axis=1).min() >= 178


def test_instance_control_and_inverse():
    track = np.array([[-1, 0, 3], [3, 17, -1]])
    img = C.instance_control(track)
    assert img[0, 0].tolist() == [0, 0, 0] and img[1, 2].tolist() == [0, 0, 0]   # 背景黑色
    assert np.array_equal(img[0, 2], img[1, 0])                                 # 同一 track 同色
    assert np.array_equal(img[1, 1], C.track_colors_bgr([17])[0])
    assert np.array_equal(C.instance_from_control(img, [0, 3, 17, 42]), track)


# ---------------------------------------------------------------- 边缘 ----


def test_edge_masked_classes_do_not_produce_edges():
    """左半边是 Roads（保留），右半边是 Buildings（掩蔽）。两边内部各画一个高对比度的方块。
    只有路面上的方块应该有边缘；楼面上的方块完全不出现。"""
    h, w = 80, 160
    bgr = np.full((h, w, 3), 100, np.uint8)
    tags = np.zeros((h, w), np.uint8)
    tags[:, : w // 2] = 1          # Roads
    tags[:, w // 2:] = 3           # Buildings
    bgr[20:60, 20:60] = 250        # 路面上的白块
    bgr[20:60, 100:140] = 250      # 楼面上的白块
    edges = C.edge_control(bgr, tags)
    assert set(np.unique(edges)) <= {0, 255}
    assert edges[15:65, 15:65].sum() > 0                    # 路面方块的边出现
    assert edges[:, w // 2 + 3:].sum() == 0                 # 楼面一侧完全没有边缘
    # 换成也保留 Buildings，楼面方块的边就出现了
    edges2 = C.edge_control(bgr, tags, keep_tags=(1, 3))
    assert edges2[15:65, 95:145].sum() > 0


def test_official_canny_tags():
    # 官方 yaml 按 BGR 实际生效的 8 个类别：路、人行道、杆、交通灯、标志、Other、车道线、Ground
    assert set(C.OFFICIAL_CANNY_TAGS) == {1, 2, 6, 7, 8, 22, 24, 25}


# ---------------------------------------------------------------- 缩放 ----


def test_resize_keeps_segmentation_colors_in_palette():
    rng = np.random.default_rng(1)
    tags = rng.integers(0, 29, (36, 64)).astype(np.uint8)
    tags = cv2.resize(tags, (128, 72), interpolation=cv2.INTER_NEAREST)      # 造出大块区域和很多边界
    track = rng.integers(-1, 5, (72, 128)).astype(np.int32)
    bgr = rng.integers(0, 256, (72, 128, 3)).astype(np.uint8)
    depth = rng.uniform(1, 100, (72, 128)).astype(np.float32)
    out = compute_controls(bgr, depth, tags, track, ControlParams(), ["semantic", "instance", "edge", "depth"],
                           size_wh=(50, 30))
    assert out["semantic"].shape == (30, 50, 3)
    palette = {tuple(c) for c in C.CITYSCAPES_PALETTE_RGB[:, ::-1].tolist()}
    assert {tuple(c) for c in out["semantic"].reshape(-1, 3).tolist()} <= palette
    allowed = {(0, 0, 0)} | {tuple(c) for c in C.track_colors_bgr(range(5)).tolist()}
    assert {tuple(c) for c in out["instance"].reshape(-1, 3).tolist()} <= allowed
    assert set(np.unique(out["edge"])) <= {0, 255}


def test_scale_intrinsics_halves_everything():
    k = np.array([[640.0, 0, 640], [0, 640, 360], [0, 0, 1]])
    k2 = C.scale_intrinsics(k, (1280, 720), (640, 360))
    np.testing.assert_allclose(k2, [[320, 0, 320], [0, 320, 180], [0, 0, 1]])


# ------------------------------------------------------------ 帧映射 ----


def test_plan_frames():
    avail = range(200)
    assert plan_frames(avail, 0, 93) == list(range(93))
    assert plan_frames(avail, 10, 3, stride=2) == [10, 12, 14]
    assert plan_frames(avail, 195) == [195, 196, 197, 198, 199]
    with pytest.raises(ValueError):
        plan_frames(avail, 150, 93)                           # 超出数据末尾：报错，不悄悄截短


def test_frame_map():
    m = build_frame_map([10, 12, 14], [0.5, 0.6, 0.7], fps=16)
    assert [r["data_frame"] for r in m] == [10, 12, 14]
    assert m[2]["video_frame"] == 2 and m[2]["video_time_s"] == pytest.approx(2 / 16)
    assert m[1]["labels"] == "labels/000012.json" and m[1]["time_s"] == 0.6


def test_templates_use_official_field_names():
    files = {"rgb": "rgb.mp4", "depth": "depth.mp4", "semantic": "semantic.mp4", "edge": "edge.mp4"}
    spec = transfer2_5_spec("x", files)
    assert spec["video_path"] == "rgb.mp4" and spec["seg"]["control_path"] == "semantic.mp4"
    assert set(spec) <= {"name", "prompt", "video_path", "guidance", "depth", "edge", "seg", "vis"}
    toml = transfer1_toml(files)
    assert 'input_video_path = "rgb.mp4"' in toml and "[edge]" in toml and "[seg]" in toml


# ---------------------------------------------------------------- 视频 ----


def test_video_write_read_roundtrip(tmp_path):
    from conditioning.video import read_video, video_info, write_video
    h, w = 48, 64
    ramp = np.tile(np.linspace(0, 255, w).astype(np.uint8), (h, 1))
    frames = [np.roll(ramp, 4 * i, axis=1) for i in range(7)]
    path = str(tmp_path / "g.mp4")
    params = write_video(path, frames, fps=16, crf=0)
    assert params["frames"] == 7
    info = video_info(path)
    assert (info["frames"], info["width"], info["height"]) == (7, w, h)
    assert info["fps"] == pytest.approx(16)
    back = list(read_video(path))
    assert len(back) == 7
    for a, b in zip(back, frames):
        # 灰度图：crf=0 时只剩 RGB↔YUV（limited range）的取整误差，最多 1–2 级
        assert np.abs(a.astype(int) - b[..., None]).max() <= 2
    # 只取某几帧
    sub = list(read_video(path, [2, 5]))
    assert len(sub) == 2 and np.array_equal(sub[1], back[5])


def test_video_rejects_odd_size_for_yuv420p(tmp_path):
    from conditioning.video import write_video
    with pytest.raises(ValueError):
        write_video(str(tmp_path / "odd.mp4"), [np.zeros((5, 8), np.uint8)], fps=10)


# ------------------------------------------------------ 端到端（合成数据） ----


def _synthetic_sequence(root, n=6, h=48, w=64):
    """造一段很小的合成数据：一辆"车"（track 1）在路面上每帧右移 4 像素。"""
    from capture.dataset import SequenceWriter
    writer = SequenceWriter(str(root), with_lidar=False)
    actor_id = 300
    writer.write_meta(dict(config={"seed": 0, "weather": {"preset": "ClearNoon"}}, name="synthetic",
                           fixed_delta_s=0.05, frames=n, scenario=None,
                           camera=dict(width=w, height=h, intrinsics=[[32, 0, 32], [0, 32, 24], [0, 0, 1]]),
                           actors=[dict(track_id=1, actor_id=actor_id, type_id="vehicle.x", role=None)]))
    for i in range(n):
        rgb = np.zeros((h, w, 4), np.uint8)
        rgb[..., :3] = 90
        inst = np.zeros((h, w, 4), np.uint8)
        inst[..., 2] = 1                                       # R 通道 = 语义标签：全是 Roads
        x1, y1, x2, y2 = 4 + 4 * i, 16, 20 + 4 * i, 32
        inst[y1:y2, x1:x2, 2] = 14                             # Car
        inst[y1:y2, x1:x2, 1] = actor_id & 255                 # G = 编号低位
        inst[y1:y2, x1:x2, 0] = actor_id >> 8                  # B = 编号高位
        rgb[y1:y2, x1:x2, :3] = 200
        # 深度：编码 12 米（归一化 0.012）→ 24 位整数
        v = int(round(12.0 / 1000.0 * (256 ** 3 - 1)))
        depth = np.zeros((h, w, 4), np.uint8)
        depth[..., 2], depth[..., 1], depth[..., 0] = v & 255, (v >> 8) & 255, v >> 16
        record = dict(frame=i, time_s=0.05 * i, labels=[dict(track_id=1, visible_px=(x2 - x1) * (y2 - y1),
                                                               bbox_visible=[x1, y1, x2, y2])])
        writer.write_frame(i, rgb, depth, inst, record)


def test_export_manifest_and_alignment(tmp_path):
    from conditioning.check import check_alignment, check_export
    src, out = tmp_path / "seq", tmp_path / "ctrl"
    _synthetic_sequence(src)
    man = export_sequence(str(src), str(out), start=1, num_frames=4, stride=1, fps=16, crf=0)
    assert [m["data_frame"] for m in man["frames"]["map"]] == [1, 2, 3, 4]
    assert man["video"]["fps"] == 16 and man["source"]["name"] == "synthetic"
    on_disk = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    assert on_disk["frames"]["map"][3]["labels"] == "labels/000004.json"
    for name in ("rgb", "depth", "semantic", "instance", "edge"):
        assert os.path.exists(os.path.join(out, f"{name}.mp4"))
    assert os.path.exists(os.path.join(out, "cosmos_transfer2_5_spec.json"))
    res = check_export(str(out))
    assert res["frames_checked"] == 4
    assert res["instance"]["fg_pixel_acc"] > 0.95
    assert res["semantic"]["inner_acc"] > 0.999
    # 12 米处的深度：误差在一两级灰度之内（每级 ≈ 4.6%）
    b = [x for x in res["depth"]["bins"] if x["range_m"] == [10.0, 20.0]][0]
    assert b["rel_err_median"] < 0.1
    align = check_alignment(str(out), num_frames=2, min_px=10, offset=1)
    assert align["aligned_inside_ratio"] > 0.95
    assert align["shifted_inside_ratio"] < align["aligned_inside_ratio"]
    # 紧框 IoU：对齐时几乎是 1；错开一帧（目标右移 4 像素，宽 16）时明显下降
    assert align["aligned_box_iou"] > 0.9 > align["shifted_box_iou"]
