"""Cosmos 任务包（conditioning/jobs.py）和云端运行脚本里纯函数的单元测试。不需要 CARLA 服务器或 GPU。

窗口选择的测试都用"手算就知道答案"的距离序列：最近点在中间、在两端、有 NaN、帧数不够。
"""
import importlib.util
import json
import math
import os

import numpy as np
import pytest

from conditioning import jobs as J

# ----------------------------------------------------------- 窗口选择 ----


def test_window_centered_on_closest_frame():
    # 200 帧，距离在第 100 帧最小（V 字形）。93 帧窗口中心在第 46 帧 → start = 100 − 46 = 54，窗口 [54, 146]
    d = [abs(i - 100) + 5.0 for i in range(200)]
    assert J.closest_frame(d) == (100, 5.0)
    start = J.choose_window(d, 93)
    assert start == 54
    assert start + 46 == 100


def test_window_clamped_to_both_ends():
    # 最近在第 3 帧：100 帧数据 → 窗口从 0 开始
    d = [abs(i - 3) for i in range(100)]
    assert J.choose_window(d, 93) == 0
    # 最近在第 98 帧：100 帧数据 → 窗口夹到 100 − 93 = 7
    d = [abs(i - 98) for i in range(100)]
    assert J.choose_window(d, 93) == 7
    # 正好 93 帧：只有一种窗口
    assert J.choose_window([1.0] * 93, 93) == 0


def test_window_ignores_nan_and_none():
    # 第 10 帧没有目标（NaN）、第 11 帧是 None，它们不能被当成"最近"；真正的最近在第 50 帧
    d = [20.0] * 120
    d[10] = math.nan
    d[11] = None
    d[50] = 3.0
    assert J.closest_frame(d) == (50, 3.0)
    assert J.choose_window(d, 21) == 50 - 10


def test_window_ties_take_earliest():
    d = [9.0, 2.0, 2.0, 9.0, 9.0]
    assert J.closest_frame(d)[0] == 1


def test_window_errors():
    with pytest.raises(ValueError, match="不足"):
        J.choose_window([1.0] * 92, 93)              # 不补帧
    with pytest.raises(ValueError, match="没有任何一帧"):
        J.choose_window([math.nan] * 100, 93)       # 全程没有目标
    with pytest.raises(ValueError):
        J.choose_window([1.0] * 10, 0)


def test_target_distances_takes_min_over_participants_and_skips_ego():
    records = [
        {"labels": [{"track_id": 1, "distance": 12.0}, {"track_id": 2, "distance": 7.5}, {"track_id": 5, "distance": 1.0}]},
        {"labels": [{"track_id": 5, "distance": 1.0}]},     # 只有非参与者 → NaN
        {"labels": []},
    ]
    d = J.target_distances(records, [1, 2])
    assert d[0] == 7.5 and math.isnan(d[1]) and math.isnan(d[2])
    meta = {"scenario": {"entities": [{"role": "hero", "track_id": 0}, {"role": "cutter", "track_id": 1}]}}
    assert J.target_track_ids(meta) == [1]
    with pytest.raises(ValueError):
        J.target_track_ids({"scenario": None})


def _rec(*objs):
    """一帧的记录：objs 是 (track_id, distance_m, visible_px)。"""
    return {"labels": [{"track_id": t, "distance": d, "visible_px": v} for t, d, v in objs]}


def test_select_window_prefers_closest_visible_frame():
    # 9 帧，参与者 track 1。第 2 帧最近（1 米）但不可见（并排在相机视野外）；
    # 可见帧里最近的是第 6 帧（4 米）。窗口 3 帧 → 中心在窗口第 1 帧 → start = 6 − 1 = 5，窗口 [5, 7]
    dist = [9, 5, 1, 3, 8, 6, 4, 7, 9]
    vis = [10, 0, 0, 0, 10, 10, 10, 10, 0]
    records = [_rec((1, d, v), (2, 0.5, 999)) for d, v in zip(dist, vis)]   # track 2 不是参与者，永远不算
    w = J.select_window(records, [1], num_frames=3)
    assert (w["center_frame"], w["center_distance_m"], w["start"]) == (6, 4.0, 5)
    assert w["rule"] == "closest_visible" and w["fallback"] is False
    assert w["visible_frames_in_window"] == 3          # 第 5、6、7 帧都可见
    assert w["visible_frames_total"] == 5
    # 对照：旧规则（不看可见性）会选第 2 帧
    assert J.closest_frame(J.target_distances(records, [1]))[0] == 2


def test_select_window_falls_back_when_never_visible():
    # 目标全程不可见：退回所有帧里最近（第 3 帧，2 米），标记 fallback；窗口 [2, 4]，窗口内可见 0 帧
    records = [_rec((1, d, 0)) for d in [9, 7, 5, 2, 6, 8]]
    w = J.select_window(records, [1], num_frames=3)
    assert w["rule"] == "closest_any" and w["fallback"] is True
    assert (w["center_frame"], w["center_distance_m"], w["start"]) == (3, 2.0, 2)
    assert w["visible_frames_in_window"] == 0 and w["visible_frames_total"] == 0


# ------------------------------------------------------------- 提示词 ----


def test_prompts_are_english_and_short():
    assert {"clear_noon", "heavy_rain", "night"} <= set(J.PROMPTS)
    for name, text in J.PROMPTS.items():
        assert 0 < J.word_count(text) < 300, name
        assert text.isascii(), name                 # 英文：不混入中文标点
        assert "dashcam" in text.lower()


# ------------------------------------------------------------ spec 格式 ----

# 官方 cosmos_transfer2/config.py 里 InferenceArguments / ControlConfig 认识的键（extra="forbid"：多一个就报错）
_OFFICIAL_TOP_KEYS = {"name", "prompt_path", "prompt", "negative_prompt", "seed", "guidance", "video_path", "max_frames",
                      "context_frame_index", "image_context_path", "num_conditional_frames", "resolution", "sigma_max",
                      "num_video_frames_per_chunk", "num_steps", "show_control_condition", "show_input",
                      "keep_input_resolution", "edge", "depth", "vis", "seg", "guided_generation_mask",
                      "guided_generation_step_threshold", "guided_generation_foreground_labels"}
_OFFICIAL_CONTROL_KEYS = {"control_path", "control_weight", "mask_path", "mask_prompt",
                          "preset_edge_threshold", "preset_blur_strength", "control_prompt"}


def test_spec_fields_and_relative_paths():
    s = J.build_spec("a__night__seg", "p", "../_controls/a", "seg", seed=7)
    assert set(s) <= _OFFICIAL_TOP_KEYS
    assert s == {"name": "a__night__seg", "prompt": "p", "video_path": "../_controls/a/rgb.mp4", "guidance": 3,
                 "seed": 7, "seg": {"control_path": "../_controls/a/semantic.mp4", "control_weight": 1.0}}
    m = J.build_spec("x", "p", "../c", "edge_depth_seg")
    assert {k for k in m if k in ("edge", "depth", "seg", "vis")} == {"edge", "depth", "seg"}
    for key in ("edge", "depth", "seg"):
        assert set(m[key]) <= _OFFICIAL_CONTROL_KEYS
        assert 0.0 <= m[key]["control_weight"] <= 1.0
    assert m["depth"]["control_path"] == "../c/depth.mp4"
    assert J.build_spec("x", "p", "../c", "seg_instance")["seg"]["control_path"] == "../c/instance.mp4"
    with pytest.raises(ValueError):
        J.build_spec("x", "p", "../c", "blur")
    with pytest.raises(ValueError):
        J.build_spec("x", "p", "../c", "edge", guidance=8)


def test_output_relpath_matches_official_naming():
    # 官方把结果写成 <output_dir>/<name>.mp4
    assert J.output_relpath("edge", "a__b__edge") == "outputs/edge/a__b__edge.mp4"
    assert J.output_relpath("edge", "n", model="edge/distilled") == "outputs/edge__edge-distilled/n.mp4"


# ------------------------------------------------------- 端到端（合成数据） ----


def _synthetic_scenario(root, n=12, h=48, w=64, closest=8):
    """一段很小的场景数据：参与者 track 1（role=walker）的距离 = |i − closest| + 2 米；还有一个非参与者 track 2 始终 1 米。"""
    from capture.dataset import SequenceWriter
    writer = SequenceWriter(str(root), with_lidar=False)
    writer.write_meta(dict(
        config={"seed": 0, "weather": {"preset": "ClearNoon"}}, name="synthetic_scn", fixed_delta_s=0.05, frames=n,
        map="Town10HD_Opt", camera=dict(width=w, height=h, intrinsics=[[32, 0, 32], [0, 32, 24], [0, 0, 1]]),
        actors=[dict(track_id=0, actor_id=10, type_id="vehicle.ego", role="hero"),
                dict(track_id=1, actor_id=11, type_id="walker.x", role="walker"),
                dict(track_id=2, actor_id=12, type_id="vehicle.x", role=None)],
        scenario=dict(entities=[dict(role="hero", track_id=0, actor_id=10, type_id="vehicle.ego"),
                                dict(role="walker", track_id=1, actor_id=11, type_id="walker.x")])))
    v = int(round(12.0 / 1000.0 * (256 ** 3 - 1)))
    for i in range(n):
        rgb = np.full((h, w, 4), 90, np.uint8)
        inst = np.zeros((h, w, 4), np.uint8)
        inst[..., 2] = 1
        depth = np.zeros((h, w, 4), np.uint8)
        depth[..., 2], depth[..., 1], depth[..., 0] = v & 255, (v >> 8) & 255, v >> 16
        labels = [dict(track_id=2, role=None, distance=1.0, visible_px=50),
                  dict(track_id=1, role="walker", distance=abs(i - closest) + 2.0, visible_px=50)]
        writer.write_frame(i, rgb, depth, inst, dict(frame=i, time_s=0.05 * i, labels=labels))


def test_build_job_end_to_end(tmp_path):
    from conditioning.video import video_info
    src, out = tmp_path / "scn_a", tmp_path / "jobs"
    _synthetic_scenario(src)
    # 12 帧、最近在第 8 帧、窗口 5 帧：start = 8 − 2 = 6，窗口 [6, 10]
    job = J.build_job(str(src), str(out), "night", num_frames=5, combos=("edge", "edge_depth_seg"))
    assert job["window"]["start"] == 6 and job["window"]["center_frame"] == 8
    assert job["window"]["center_distance_m"] == 2.0          # 非参与者 track 2（1 米）被排除
    assert job["window"]["target_roles"] == ["walker"]
    assert job["window"]["rule"] == "closest_visible" and job["window"]["fallback"] is False
    assert job["window"]["visible_frames_in_window"] == 5
    assert job["frames"]["data_frames"] == [6, 7, 8, 9, 10]
    assert job["prompt"] == J.PROMPTS["night"]

    job_dir = out / "scn_a__night"
    on_disk = json.load(open(job_dir / "job.json", encoding="utf-8"))
    assert on_disk["frames"]["data_frames"] == [6, 7, 8, 9, 10]
    # spec 里的相对路径以 spec 所在目录为基准，解析出来必须是真实存在的文件
    spec = json.load(open(job_dir / "spec_edge_depth_seg.json", encoding="utf-8"))
    for p in (spec["video_path"], spec["edge"]["control_path"], spec["depth"]["control_path"],
              spec["seg"]["control_path"]):
        assert not os.path.isabs(p) and os.path.exists(os.path.join(job_dir, p)), p
    assert spec["video_path"] == "../_controls/scn_a/rgb.mp4"
    info = video_info(str(out / "_controls" / "scn_a" / "rgb.mp4"))
    assert info["frames"] == 5 and (info["width"], info["height"]) == (64, 48)
    man = json.load(open(out / "_controls" / "scn_a" / "manifest.json", encoding="utf-8"))
    assert [m["data_frame"] for m in man["frames"]["map"]] == job["frames"]["data_frames"]

    # 第二个变体共用同一份控制视频：不重新编码（文件修改时间不变）
    mtime = os.path.getmtime(out / "_controls" / "scn_a" / "rgb.mp4")
    J.build_job(str(src), str(out), "heavy_rain", num_frames=5, combos=("seg",))
    assert os.path.getmtime(out / "_controls" / "scn_a" / "rgb.mp4") == mtime
    assert (out / "scn_a__heavy_rain" / "spec_seg.json").exists()

    with pytest.raises(ValueError, match="不足"):
        J.build_job(str(src), str(tmp_path / "jobs2"), "night", num_frames=13)


# ------------------------------------------------- cloud/run_jobs.py 的纯函数 ----


def _load_run_jobs():
    path = os.path.join(os.path.dirname(__file__), os.pardir, "cloud", "run_jobs.py")
    spec = importlib.util.spec_from_file_location("run_jobs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_jobs_parse_ffprobe_and_compare():
    R = _load_run_jobs()
    probe = {"streams": [{"width": 1280, "height": 720, "r_frame_rate": "20/1", "avg_frame_rate": "20/1",
                          "nb_read_frames": "93"}]}
    info = R.parse_ffprobe(probe)
    assert info == {"frames": 93, "width": 1280, "height": 720, "fps": 20.0}
    assert R.parse_ffprobe({"streams": [{"width": 2, "height": 2, "r_frame_rate": "30000/1001",
                                         "nb_read_frames": "1"}]})["fps"] == pytest.approx(29.97, abs=1e-2)
    same = R.compare_videos(info, dict(info))
    assert same["frames_match"] and same["size_match"] and same["fps_match"] and same["all_match"]
    diff = R.compare_videos(info, dict(info, frames=92, height=704))
    assert not diff["frames_match"] and not diff["size_match"] and not diff["all_match"]


def test_run_jobs_command_and_output_dir():
    R = _load_run_jobs()
    cmd = R.inference_command("/r/.venv/bin/python", "/r", "/j/spec_edge.json", "/j/outputs/edge", None)
    assert cmd == ["/r/.venv/bin/python", "/r/examples/inference.py", "-i", "/j/spec_edge.json",
                   "-o", "/j/outputs/edge", "--disable-guardrails"]
    cmd = R.inference_command("py", "/r", "s.json", "o", "edge/distilled")
    assert cmd[-4:] == ["--model", "edge/distilled", "--num-steps", "4"]
    # 输出目录规则与 conditioning.jobs.output_relpath 一致
    assert R.output_subdir("edge", "edge/distilled") == "edge__edge-distilled"
    assert R.output_subdir("seg", None) == "seg"
