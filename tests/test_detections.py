"""evaluation/detections.py 的单元测试：检测结果 JSONL 的格式、校验、类别映射。不需要 torch 或 GPU。

文件都在 tmp_path 里现写现读；坏文件每次只坏一处，确认报错能指到那一行。
"""
import json

import numpy as np
import pytest

from evaluation import detections as D

HEADER = {"type": "header", "video": "cut_in_0000__clear_noon__edge.mp4", "role": "generated",
          "scene": "cut_in_0000", "job": "cut_in_0000__clear_noon", "combo": "edge",
          "detector": "fasterrcnn_resnet50_fpn",
          "weights": "FasterRCNN_ResNet50_FPN_Weights.COCO_V1", "score_thresh": 0.05,
          "width": 1280, "height": 720, "frames": 2, "torch": "2.5.1", "torchvision": "0.20.1",
          "created": "2026-11-17T00:00:00+00:00"}


def _frame_line(k, boxes=(), scores=(), labels=()):
    return {"type": "frame", "frame": k, "boxes": [list(b) for b in boxes], "scores": list(scores),
            "labels": list(labels)}


def _write_lines(path, objs):
    path.write_text("\n".join(json.dumps(o) for o in objs) + "\n")
    return str(path)


# ----------------------------------------------------------- 类别映射 ----


def test_coco_ids_map_to_eval_classes():
    # torchvision _COCO_CATEGORIES：1 person、2 bicycle、3 car、4 motorcycle、6 bus、8 truck
    assert D.coco_to_eval(1) == "person"
    assert [D.coco_to_eval(i) for i in (3, 6, 8)] == ["vehicle"] * 3
    assert D.coco_to_eval(2) is None and D.coco_to_eval(4) is None      # 两轮车丢弃
    assert D.coco_to_eval(7) is None                                    # train：不在表里，丢弃
    assert D.coco_to_eval(10) is None                                   # traffic light


def test_frame_det_arrays_filters_by_class_and_score():
    frame = D.DetFrame(
        frame=0,
        boxes=np.array([[0, 0, 10, 10], [1, 1, 11, 11], [2, 2, 12, 12], [3, 3, 13, 13], [4, 4, 14, 14]], float),
        scores=np.array([0.9, 0.8, 0.3, 0.6, 0.95]),
        labels=np.array([3, 1, 8, 4, 6]),       # car、person、truck、motorcycle、bus
    )
    boxes, scores = D.frame_det_arrays(frame, "vehicle")
    assert scores.tolist() == [0.9, 0.3, 0.95]                      # car、truck、bus；摩托丢弃
    np.testing.assert_array_equal(boxes[:, 0], [0, 2, 4])
    boxes, scores = D.frame_det_arrays(frame, "vehicle", min_score=0.5)
    assert scores.tolist() == [0.9, 0.95]                           # truck 0.3 < 0.5 被去掉
    boxes, scores = D.frame_det_arrays(frame, "person")
    assert scores.tolist() == [0.8] and boxes.shape == (1, 4)
    # 一个都没有时形状仍是 (0, 4) / (0,)
    boxes, scores = D.frame_det_arrays(frame, "person", min_score=0.99)
    assert boxes.shape == (0, 4) and scores.shape == (0,)
    with pytest.raises(ValueError):
        D.frame_det_arrays(frame, "bicycle")


# ----------------------------------------------------------- 往返 ----


def test_round_trip(tmp_path):
    frames = [
        D.DetFrame(0, np.array([[805.25, 461.5, 1280.0, 720.0], [10.0, 20.0, 30.5, 90.0]]),
                   np.array([0.998, 0.0612]), np.array([3, 1])),
        D.DetFrame(1, np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64)),   # 空帧也要写
    ]
    path = str(tmp_path / "det.jsonl")
    D.write_detections(path, HEADER, frames)
    header, back = D.read_detections(path)
    assert header == HEADER
    assert [f.frame for f in back] == [0, 1]
    np.testing.assert_array_equal(back[0].boxes, frames[0].boxes)    # JSON 的浮点 repr 往返是精确的
    np.testing.assert_array_equal(back[0].scores, frames[0].scores)
    assert back[0].labels.tolist() == [3, 1]
    assert back[1].boxes.shape == (0, 4) and back[1].scores.shape == (0,) and back[1].labels.shape == (0,)


def test_carla_role_header_round_trip(tmp_path):
    header = dict(HEADER, role="carla", job=None, combo=None, video="carla__cut_in_0000.mp4", frames=1)
    path = str(tmp_path / "carla.jsonl")
    D.write_detections(path, header, [D.DetFrame(0, np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))])
    back, _ = D.read_detections(path)
    assert back["role"] == "carla" and back["combo"] is None


def test_blank_trailing_lines_are_ok(tmp_path):
    path = tmp_path / "det.jsonl"
    path.write_text(json.dumps(HEADER) + "\n" + json.dumps(_frame_line(0)) + "\n"
                    + json.dumps(_frame_line(1)) + "\n\n\n")
    _, frames = D.read_detections(str(path))
    assert len(frames) == 2


# ----------------------------------------------------------- 坏文件 ----


def test_skipped_frame_number_reports_line(tmp_path):
    # 第 2 行帧 0，第 3 行跳到帧 2
    path = _write_lines(tmp_path / "bad.jsonl", [HEADER, _frame_line(0), _frame_line(2)])
    with pytest.raises(D.DetectionFormatError, match=r"bad\.jsonl:3: .*帧号应为 1"):
        D.read_detections(path)


def test_inverted_box_reports_line(tmp_path):
    # x2 < x1（框写反了）
    path = _write_lines(tmp_path / "bad.jsonl",
                        [HEADER, _frame_line(0), _frame_line(1, [(300.0, 10.0, 200.0, 50.0)], [0.9], [3])])
    with pytest.raises(D.DetectionFormatError, match=r":3: .*x2 > x1"):
        D.read_detections(path)


def test_box_outside_image_reports_line(tmp_path):
    # 右边界 1920 > 1280：像是在 1080p 上检测后没换回原分辨率
    path = _write_lines(tmp_path / "bad.jsonl",
                        [HEADER, _frame_line(0, [(1500.0, 10.0, 1920.0, 50.0)], [0.9], [3]), _frame_line(1)])
    with pytest.raises(D.DetectionFormatError, match=r":2: .*超出图像"):
        D.read_detections(path)


def test_length_mismatch_and_wrong_frame_count(tmp_path):
    path = _write_lines(tmp_path / "a.jsonl",
                        [HEADER, _frame_line(0, [(0, 0, 10, 10)], [0.9, 0.8], [3]), _frame_line(1)])
    with pytest.raises(D.DetectionFormatError, match=r":2: .*长度不一致"):
        D.read_detections(path)
    # 文件头说 2 帧，只写了 1 帧
    path = _write_lines(tmp_path / "b.jsonl", [HEADER, _frame_line(0)])
    with pytest.raises(D.DetectionFormatError, match="2 帧.*1 帧"):
        D.read_detections(path)


def test_bad_header(tmp_path):
    no_role = {k: v for k, v in HEADER.items() if k != "role"}
    with pytest.raises(D.DetectionFormatError, match=r":1: .*role"):
        D.read_detections(_write_lines(tmp_path / "a.jsonl", [no_role, _frame_line(0), _frame_line(1)]))
    # carla 原视频不该有控制组合
    carla_with_combo = dict(HEADER, role="carla", job=None)
    with pytest.raises(D.DetectionFormatError, match=r":1: .*combo"):
        D.read_detections(_write_lines(tmp_path / "b.jsonl", [carla_with_combo, _frame_line(0), _frame_line(1)]))
    # 第一行不是文件头
    with pytest.raises(D.DetectionFormatError, match=r":1: "):
        D.read_detections(_write_lines(tmp_path / "c.jsonl", [_frame_line(0)]))
    # 空文件
    (tmp_path / "d.jsonl").write_text("")
    with pytest.raises(D.DetectionFormatError, match="空"):
        D.read_detections(str(tmp_path / "d.jsonl"))


def test_invalid_json_and_bad_values(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(HEADER) + "\n{not json\n")
    with pytest.raises(D.DetectionFormatError, match=r":2: .*JSON"):
        D.read_detections(str(path))
    bad_score = _write_lines(tmp_path / "b.jsonl", [HEADER, _frame_line(0, [(0, 0, 10, 10)], [1.5], [3])])
    with pytest.raises(D.DetectionFormatError, match=r":2: .*分数"):
        D.read_detections(bad_score)
    bad_label = _write_lines(tmp_path / "c.jsonl", [HEADER, _frame_line(0, [(0, 0, 10, 10)], [0.5], [0])])
    with pytest.raises(D.DetectionFormatError, match=r":2: .*类别 id"):
        D.read_detections(bad_label)


def test_writer_refuses_bad_data(tmp_path):
    bad = D.DetFrame(0, np.array([[10.0, 10.0, 5.0, 20.0]]), np.array([0.9]), np.array([3]))
    with pytest.raises(ValueError, match="x2 > x1"):
        D.write_detections(str(tmp_path / "x.jsonl"), dict(HEADER, frames=1), [bad])
    assert not (tmp_path / "x.jsonl").exists()      # 校验在写文件之前


def test_header_scene_and_job_rules(tmp_path):
    # scene 是找 CARLA 对照的钥匙；carla 原视频不属于某个任务（job = null）；生成视频的 job 必须属于这个 scene
    frames = [_frame_line(0), _frame_line(1)]
    bad = [dict(HEADER, scene=""),                                   # scene 为空
           dict(HEADER, role="carla", combo=None),                   # carla 却带了 job
           dict(HEADER, job="lead_brake_0000__clear_noon"),          # job 不属于这个 scene
           dict(HEADER, job=None)]                                   # 生成视频没有 job
    for i, header in enumerate(bad):
        with pytest.raises(D.DetectionFormatError):
            D.read_detections(_write_lines(tmp_path / f"h{i}.jsonl", [header] + frames))
