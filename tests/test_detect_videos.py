"""cloud/detect_videos.py（Colab 上跑的检测脚本）里纯函数的单元测试。不需要 torch、cv2 或 GPU。

这个脚本在 Colab 上不能 import 本仓库，所以 JSONL 的写法和校验是重新实现的一份。这里的测试保证两份一致：
用脚本自己的函数写文件，再用 evaluation.detections.read_detections 读回来；坏文件两边都要拒收。
"""
import importlib.util
import json
import os

import pytest

from evaluation import detections as D


def _load():
    path = os.path.join(os.path.dirname(__file__), os.pardir, "cloud", "detect_videos.py")
    spec = importlib.util.spec_from_file_location("detect_videos", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _load()


def test_module_does_not_import_torch_at_top_level():
    # 本机 conda 环境没有 torch：能走到这里本身就说明顶层没 import；再确认模块命名空间里没有它们
    assert not {"torch", "torchvision", "cv2"} & set(vars(V))


def test_format_constants_match_evaluation():
    # 两份实现靠这几个常量对齐，改了一边忘了另一边，这里先失败
    assert V.HEADER_KEYS == D.HEADER_KEYS
    assert V.ROLES == D.ROLES
    assert V.COCO_NUM_CLASSES == D.COCO_NUM_CLASSES
    assert V.BOX_TOL_PX == D.BOX_TOL_PX


# --------------------------------------------------------------- 识别视频 ----


@pytest.mark.parametrize("path, role, scene, job, combo, out_name", [
    ("data/step7/videos/carla__cut_in_0000.mp4", "carla", "cut_in_0000", None, None, "carla__cut_in_0000.jsonl"),
    ("/x/jobs/smoke/_controls/lead_brake_0000/rgb.mp4", "carla", "lead_brake_0000", None, None,
     "carla__lead_brake_0000.jsonl"),
    ("cut_in_0000__clear_noon__edge.mp4", "generated", "cut_in_0000", "cut_in_0000__clear_noon", "edge",
     "cut_in_0000__clear_noon__edge.jsonl"),
    # 组合名、变体名、场景类型里都可以有单个下划线
    ("/content/r/pedestrian_crossing_0000__heavy_rain__edge_depth_seg.mp4", "generated", "pedestrian_crossing_0000",
     "pedestrian_crossing_0000__heavy_rain", "edge_depth_seg",
     "pedestrian_crossing_0000__heavy_rain__edge_depth_seg.jsonl"),
    ("cut_in_0000__clear_noon__edge_auto.mp4", "generated", "cut_in_0000", "cut_in_0000__clear_noon", "edge_auto",
     "cut_in_0000__clear_noon__edge_auto.jsonl"),
    # run_jobs.py 的原始输出位置：outputs/<组合>/<name>.mp4
    ("/j/smoke/cut_in_0000__night/outputs/seg/cut_in_0000__night__seg.mp4", "generated", "cut_in_0000",
     "cut_in_0000__night", "seg", "cut_in_0000__night__seg.jsonl"),
    # 扩展名大小写不敏感
    ("carla__cut_in_0000.MP4", "carla", "cut_in_0000", None, None, "carla__cut_in_0000.jsonl"),
])
def test_classify_recognized(path, role, scene, job, combo, out_name):
    info = V.classify_video(path)
    assert info == {"role": role, "scene": scene, "job": job, "combo": combo, "out_name": out_name}


@pytest.mark.parametrize("path, reason_part", [
    # _controls 下除 rgb.mp4 以外都是控制视频
    ("/x/_controls/lead_brake_0000/edge.mp4", "控制视频"),
    ("/x/_controls/lead_brake_0000/depth.mp4", "控制视频"),
    ("/x/_controls/lead_brake_0000/semantic.mp4", "控制视频"),
    ("/x/_controls/not_a_scene/rgb.mp4", "不是场景名"),
    # Cosmos 输出目录里的控制图：不先排除的话会被当成组合名 edge_control_edge 的生成视频
    ("/j/outputs/edge/cut_in_0000__clear_noon__edge_control_edge.mp4", "_control"),
    ("data/cosmos_jobs/colab_run1/edge_auto_control.mp4", "_control"),
    # colab_run1 里没按约定命名的文件
    ("data/cosmos_jobs/colab_run1/rgb.mp4", "文件名不是"),
    ("data/cosmos_jobs/colab_run1/edge.mp4", "文件名不是"),
    ("cut_in_0000__clear_noon.mp4", "文件名不是"),                      # 只有两段
    ("a__b__c__d.mp4", "文件名不是"),                                     # 四段
    ("cut_in__clear_noon__edge.mp4", "不是场景名"),                       # 场景名缺 4 位编号
    ("cut_in_000__clear_noon__edge.mp4", "不是场景名"),                   # 编号只有 3 位
    ("carla__cut_in.mp4", "不是场景名"),
    ("cut_in_0000__Clear_Noon__edge.mp4", "变体名"),
    ("cut_in_0000__clear_noon__edge-depth.mp4", "组合名"),
    ("carla__cut_in_0000.jsonl", "不是 .mp4"),
    # distilled 等 --model 的输出：文件名与基础模型相同，靠父目录区分不了组合名，跳过
    ("/j/cut_in_0000__clear_noon/outputs/edge__edge-distilled/cut_in_0000__clear_noon__edge.mp4", "--model"),
])
def test_classify_skipped(path, reason_part):
    info, reason = V.explain_video(path)
    assert info is None and V.classify_video(path) is None
    assert reason_part in reason


def test_resolve_duplicates():
    a = {"path": "zip/carla__cut_in_0000.mp4", "out_name": "carla__cut_in_0000.jsonl", "sha256": "s1"}
    a_again = {"path": "run3/_controls/cut_in_0000/rgb.mp4", "out_name": "carla__cut_in_0000.jsonl", "sha256": "s1"}
    g1 = {"path": "zip/cut_in_0000__clear_noon__edge.mp4", "out_name": "cut_in_0000__clear_noon__edge.jsonl",
          "sha256": "s2"}
    g2 = {"path": "run3/cut_in_0000__clear_noon__edge.mp4", "out_name": "cut_in_0000__clear_noon__edge.jsonl",
          "sha256": "s3"}
    other = {"path": "zip/carla__lead_brake_0000.mp4", "out_name": "carla__lead_brake_0000.jsonl", "sha256": "s4"}
    kept, skipped = V.resolve_duplicates([a, g1, a_again, other, g2])
    # 内容相同：留第一个；内容不同：两个都跳过；其余照常，顺序不变
    assert kept == [a, other]
    assert [s["path"] for s in skipped] == [g1["path"], a_again["path"], g2["path"]]
    assert "内容相同" in skipped[1]["reason"] and "内容不同" in skipped[0]["reason"]


def test_frame_count_warning():
    assert V.frame_count_warning(93, 93, None) is None
    assert V.frame_count_warning(3, 93, 3) is None             # 冒烟只读 3 帧，不算问题
    assert V.frame_count_warning(92, 93, None) is not None     # 少读了一帧（尾部损坏之类）
    assert V.frame_count_warning(5, 5, 10) is None             # max_frames 比视频长
    assert V.frame_count_warning(93, 0, None) is not None      # 容器没有帧数信息


# ------------------------------------------------------- 写文件、读回校验 ----

def _header(V, role, frames, **extra):
    if role == "carla":
        info = V.classify_video("carla__cut_in_0000.mp4")
        video = "carla__cut_in_0000.mp4"
    else:
        info = V.classify_video("cut_in_0000__clear_noon__edge_depth_seg.mp4")
        video = "cut_in_0000__clear_noon__edge_depth_seg.mp4"
    return V.make_header(video, info, 1280, 720, frames, "2.15.0+cpu", "0.29.2+cpu",
                         created="2026-11-17T00:00:00+00:00", extra=extra or None)


def test_frame_record_rounding_and_clipping():
    boxes = [[805.2345, 461.7, 1280.0001, 720.00003],     # 右下角浮点越界 < 0.5 像素 → 拉回 1280、720
             [10.0, 10.0, 10.004, 20.0],                    # 宽 0.004 像素，取两位小数后 x2 == x1 → 去掉
             [-0.3, 5.0, 30.0, 40.0]]                       # 左边 -0.3 → 0
    rec, dropped = V.frame_record(7, boxes, [0.99812345678, 0.5, 0.0612], [3, 1, 8], 1280, 720)
    assert dropped == 1
    assert rec == {"type": "frame", "frame": 7,
                   "boxes": [[805.23, 461.7, 1280.0, 720.0], [0.0, 5.0, 30.0, 40.0]],
                   "scores": [0.998123, 0.0612], "labels": [3, 8]}
    # 越界超过容差说明分辨率错了（例如缩放后才检测），必须报错，不能悄悄拉回
    with pytest.raises(ValueError, match="缩放"):
        V.frame_record(0, [[0, 0, 1333.0, 750.0]], [0.9], [3], 1280, 720)
    with pytest.raises(ValueError, match="长度不一致"):
        V.frame_record(0, [[0, 0, 1, 1]], [0.9, 0.8], [3], 1280, 720)


@pytest.mark.parametrize("role", ["generated", "carla"])
def test_written_file_passes_read_detections(tmp_path, role):
    header = _header(V, role, 3, video_sha256="abc", device="cpu", gpu=None, elapsed_s=1.5, max_frames=3)
    raw = [  # 三帧假检测：一帧两个框、一帧空、一帧有轻微越界和一个退化框
        ([[805.2, 461.7, 1280.0, 720.0], [100.0, 200.0, 150.5, 300.25]], [0.998, 0.051], [3, 1]),
        ([], [], []),
        ([[0.0, 0.0, 1280.0003, 10.0], [5.0, 5.0, 5.001, 9.0]], [0.7, 0.6], [8, 3]),
    ]
    frames = []
    for k, (b, s, l) in enumerate(raw):
        rec, _ = V.frame_record(k, b, s, l, 1280, 720)
        frames.append(rec)
    path = str(tmp_path / "out.jsonl")
    V.write_detections_atomic(path, header, frames)
    assert not os.path.exists(path + ".tmp")

    back_header, back_frames = D.read_detections(path)
    assert back_header == header                              # 额外字段原样保留，read_detections 不拒收
    assert back_header["role"] == role
    if role == "carla":
        assert back_header["job"] is None and back_header["combo"] is None
    else:
        assert back_header["job"] == "cut_in_0000__clear_noon" and back_header["combo"] == "edge_depth_seg"
    assert [f.frame for f in back_frames] == [0, 1, 2]
    assert back_frames[0].boxes.tolist() == [[805.2, 461.7, 1280.0, 720.0], [100.0, 200.0, 150.5, 300.25]]
    assert back_frames[0].labels.tolist() == [3, 1]
    assert back_frames[1].boxes.shape == (0, 4)
    assert back_frames[2].boxes.tolist() == [[0.0, 0.0, 1280.0, 10.0]]    # 退化框已去掉
    # 脚本自己的读回校验也通过，返回同一个文件头（断点续跑靠它）
    assert V.read_checked(path) == header


def test_resume_ok():
    base = _header(V, "generated", 93, video_sha256="abc", max_frames=None, script_version=V.SCRIPT_VERSION)
    wanted = {k: base.get(k) for k in V.RESUME_KEYS}
    assert V.resume_ok(base, wanted)
    assert not V.resume_ok(base, dict(wanted, max_frames=3))          # 冒烟结果不能当全量
    assert not V.resume_ok(base, dict(wanted, video_sha256="def"))    # 视频换过
    assert not V.resume_ok(dict(base, script_version=0), wanted)      # 旧版本脚本的输出


# 每个坏样例只坏一处；脚本的写入函数和 read_detections 都必须拒收（两份校验规则一致）
_GOOD_FRAME = {"type": "frame", "frame": 0, "boxes": [[1.0, 2.0, 3.0, 4.0]], "scores": [0.5], "labels": [3]}


@pytest.mark.parametrize("header_change, frame_change", [
    ({"role": "carla"}, {}),                                   # carla 却带了 job 和 combo
    ({"job": "lead_brake_0000__clear_noon"}, {}),              # job 不属于这个 scene
    ({"scene": ""}, {}),
    ({"combo": None}, {}),                                     # 生成视频没有组合名
    ({"width": 0}, {}),
    ({"score_thresh": 1.5}, {}),
    ({}, {"frame": 1}),                                        # 帧号不从 0 开始
    ({}, {"boxes": [[3.0, 2.0, 1.0, 4.0]]}),                   # x2 < x1
    ({}, {"boxes": [[0.0, 0.0, 1281.0, 4.0]]}),                # 越界超过 0.5 像素
    ({}, {"scores": [1.2]}),
    ({}, {"labels": [91]}),                                    # COCO id 只到 90
    ({}, {"labels": [True]}),                                  # bool 不是整数
    ({}, {"scores": [0.5, 0.4]}),                              # 长度不一致
])
def test_both_validators_reject_the_same_bad_files(tmp_path, header_change, frame_change):
    header = dict(_header(V, "generated", 1), **header_change)
    frame = dict(_GOOD_FRAME, **frame_change)
    path = str(tmp_path / "bad.jsonl")
    with pytest.raises(ValueError):
        V.write_detections_atomic(path, header, [frame])
    assert not os.path.exists(path) and not os.path.exists(path + ".tmp")      # 坏数据不落盘
    # 绕过写入函数直接写出来，确认 evaluation 那一侧也拒收、脚本的读回校验也拒收
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n" + json.dumps(frame) + "\n")
    with pytest.raises(D.DetectionFormatError):
        D.read_detections(path)
    with pytest.raises(ValueError):
        V.read_checked(path)


def test_frame_count_mismatch_rejected(tmp_path):
    header = _header(V, "carla", 2)
    with pytest.raises(ValueError, match="帧"):
        V.write_detections_atomic(str(tmp_path / "x.jsonl"), header, [dict(_GOOD_FRAME)])


def test_find_videos(tmp_path):
    (tmp_path / "a" / "_controls" / "cut_in_0000").mkdir(parents=True)
    for rel in ("a/carla__cut_in_0000.mp4", "a/_controls/cut_in_0000/rgb.mp4", "a/_controls/cut_in_0000/edge.mp4",
                "a/results.jsonl", "b.mp4"):
        (tmp_path / rel).write_bytes(b"x")
    paths, missing = V.find_videos([str(tmp_path / "a"), str(tmp_path / "b.mp4"), str(tmp_path / "nope")])
    rel = [os.path.relpath(p, tmp_path) for p in paths]
    # 目录递归、只收 .mp4、排序；单个文件原样保留；不存在的记进 missing 而不是报错
    assert rel == ["a/carla__cut_in_0000.mp4", "a/_controls/cut_in_0000/edge.mp4",
                   "a/_controls/cut_in_0000/rgb.mp4", "b.mp4"]
    assert [m["path"] for m in missing] == [str(tmp_path / "nope")]
