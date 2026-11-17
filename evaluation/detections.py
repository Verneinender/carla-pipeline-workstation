"""步骤 7b：2D 检测结果的文件格式与读取。

检测器（torchvision Faster R-CNN，COCO 预训练）在 Colab 上逐帧跑视频，结果写成 JSONL 带回本机。
本机只读文件、算指标，不需要 torch。下面的格式是 Colab 脚本必须遵守的约定。

文件格式（JSON Lines，UTF-8，一行一个 JSON 对象）
=================================================

第 1 行：文件头

    {"type": "header", "video": "cut_in_0000__clear_noon__edge.mp4", "role": "generated",
     "scene": "cut_in_0000", "job": "cut_in_0000__clear_noon", "combo": "edge",
     "detector": "fasterrcnn_resnet50_fpn_v2", "weights": "FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1",
     "score_thresh": 0.05, "width": 1280, "height": 720, "frames": 93,
     "torch": "2.5.1", "torchvision": "0.20.1", "created": "2026-11-17T10:00:00+00:00"}

    | 字段 | 含义 |
    |---|---|
    | type | 固定为 "header" |
    | video | 被检测的视频文件名（不含目录） |
    | role | "generated"（Cosmos 生成的视频）或 "carla"（送进 Cosmos 的 CARLA 原视频 _controls/<场景>/rgb.mp4） |
    | scene | 场景名（例如 cut_in_0000）。评估时靠它找 CARLA 对照：同一场景的生成视频与 carla 原视频配对 |
    | job | 任务名 <场景>__<变体>（conditioning.jobs.job_name），必须以 "<scene>__" 开头；role 为 "carla" 时必须是 null——\
原视频按场景共用（_controls/<场景>/rgb.mp4），各变体的窗口相同，不属于某一个任务 |
    | combo | 控制组合名（edge、depth、seg、edge_depth_seg…）；role 为 "carla" 时必须是 null，为 "generated" 时必须是字符串 |
    | detector、weights | 检测器名称与权重名（torchvision 的构造函数名与 Weights 枚举名） |
    | score_thresh | 推理时的分数下限（box_score_thresh），低于它的框没有写进文件。算 AP 要用低阈值（0.05） |
    | width、height | 视频分辨率（像素）。框就在这个分辨率下，不缩放 |
    | frames | 视频帧数 = 后面的帧行数 |
    | torch、torchvision | 版本号字符串（torch.__version__、torchvision.__version__） |
    | created | 生成时间，ISO 8601（UTC） |

第 2 行起：每帧一行，帧号 frame 从 0 开始、连续、不跳号（没有检测结果的帧也要写，三个列表为空）

    {"type": "frame", "frame": 0, "boxes": [[805.2, 461.7, 1280.0, 720.0]], "scores": [0.998], "labels": [3]}

    | 字段 | 含义 |
    |---|---|
    | frame | 视频帧号 k（与 evaluation.gt 的 video_frame 相同；生成视频第 k 帧 = 数据帧 data_frames[k]） |
    | boxes | [[x1, y1, x2, y2], ...]，连续像素坐标、原图分辨率：x2 是右边界，宽 = x2 − x1，与真值 bbox_visible 同一约定 |
    | scores | 每个框的分数，0–1 |
    | labels | 每个框的 COCO 类别 id（torchvision 的 91 编号，见 COCO_TO_EVAL），全部类别都写，筛选在本机做 |

    torchvision 检测模型的输出直接就是这个约定，Colab 脚本照抄即可：
    boxes = output["boxes"].tolist()、scores = output["scores"].tolist()、labels = output["labels"].tolist()。
    （roi_heads.postprocess_detections 已经把框裁到图像范围内 clip_boxes_to_image，并去掉了边长 < 0.01 像素的框
    remove_small_boxes，所以合法文件里不会出现越界框和退化框。）

读取时的校验（read_detections）：文件头字段齐全；帧号从 0 开始连续；帧行数 = frames；每帧三个列表等长；
每个框 x2 > x1、y2 > y1，且在 [0, width] × [0, height] 内（允许 BOX_TOL_PX 的浮点误差）；分数在 [0, 1]；
类别 id 是 1–90 的整数。出错时报出行号。越界检查顺带能发现"Colab 脚本把视频缩放后才检测"这类分辨率错误。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .gt import EVAL_CLASSES

# torchvision 的 COCO 类别 id（91 编号，0 是背景，有 N/A 空位）→ 评估类别。
# 出处：torchvision/models/_meta.py 的 _COCO_CATEGORIES（Faster R-CNN 各 Weights 的 meta["categories"] 就是它，
# 见 torchvision/models/detection/faster_rcnn.py）。本机核对的是 torchvision 0.22.1 的源码：列表长 91，
# 下标 0 "__background__"、1 "person"、2 "bicycle"、3 "car"、4 "motorcycle"、5 "airplane"、6 "bus"、7 "train"、8 "truck"。
# 两轮车（bicycle、motorcycle）映射为 None 即丢弃：真值里两轮车框包含骑手、在两个评估类别里都只是忽略区域
# （理由见 evaluation/gt.py 的 CARLA_TO_EVAL），检测器的"两轮车"框没有可以对应的真值。
# 不在表里的类别（train、traffic light…）同样丢弃。
COCO_TO_EVAL: Dict[int, Optional[str]] = {
    1: "person",
    2: None,          # bicycle
    3: "vehicle",     # car
    4: None,          # motorcycle
    6: "vehicle",     # bus
    8: "vehicle",     # truck
}
COCO_NUM_CLASSES = 91   # 合法 id 是 1–90（0 是背景，检测器不会输出）

ROLES = ("generated", "carla")
HEADER_KEYS = ("type", "video", "role", "scene", "job", "combo", "detector", "weights", "score_thresh",
               "width", "height", "frames", "torch", "torchvision", "created")
# 框越界的容差（像素）。torchvision 把框裁到 [0, W] × [0, H]，正常文件里误差是 0；
# 留 0.5 像素只是为了不让别的写法的浮点舍入误报，远小于缩放错误会造成的偏差（几十到几百像素）。
BOX_TOL_PX = 0.5


@dataclass
class DetFrame:
    """一帧的检测结果（全部类别，未筛选）。"""
    frame: int               # 视频帧号 k
    boxes: np.ndarray        # (M, 4) float64，[x1, y1, x2, y2] 像素
    scores: np.ndarray       # (M,) float64
    labels: np.ndarray       # (M,) int64，COCO 类别 id


class DetectionFormatError(ValueError):
    """检测结果文件不符合格式约定。消息里带文件名和行号。"""


def coco_to_eval(label: int) -> Optional[str]:
    """COCO 类别 id → 评估类别；丢弃的类别返回 None。"""
    return COCO_TO_EVAL.get(int(label))


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

def frame_det_arrays(frame: DetFrame, eval_class: str, min_score: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """取一帧里属于某个评估类别、分数 ≥ min_score 的检测框（metrics.py 的输入）。

    返回 (det_boxes (M, 4) float64, det_scores (M,) float64)，顺序与文件里相同（torchvision 按分数降序输出，
    但 metrics 不应依赖这一点）。没有时返回 (0, 4) / (0,) 的空数组。
    """
    if eval_class not in EVAL_CLASSES:
        raise ValueError(f"未知的评估类别 {eval_class!r}，只能是 {EVAL_CLASSES}")
    in_class = np.array([coco_to_eval(l) == eval_class for l in frame.labels], dtype=bool)
    keep = in_class & (frame.scores >= min_score)
    return frame.boxes[keep].reshape(-1, 4), frame.scores[keep]


def _is_number(v: Any) -> bool:
    # bool 是 int 的子类，JSON 里的 true 不能当数字
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def check_header(header: Dict[str, Any]) -> None:
    """校验文件头，不合法时抛 ValueError（不带行号；read_detections 会补上）。"""
    missing = [k for k in HEADER_KEYS if k not in header]
    if missing:
        raise ValueError(f"文件头缺少字段 {missing}")
    if header["type"] != "header":
        raise ValueError(f"第一行的 type 应为 'header'，实际是 {header['type']!r}")
    if header["role"] not in ROLES:
        raise ValueError(f"role 只能是 {ROLES}，实际是 {header['role']!r}")
    if not isinstance(header["scene"], str) or not header["scene"]:
        raise ValueError(f"scene 必须是非空字符串，实际是 {header['scene']!r}")
    if header["role"] == "carla" and header["job"] is not None:
        raise ValueError(f"role 为 'carla' 时 job 必须是 null（原视频按场景共用），实际是 {header['job']!r}")
    if header["role"] == "generated" and not (isinstance(header["job"], str)
                                              and header["job"].startswith(header["scene"] + "__")):
        raise ValueError(f"role 为 'generated' 时 job 必须是以 '{header['scene']}__' 开头的任务名，实际是 {header['job']!r}")
    if header["role"] == "carla" and header["combo"] is not None:
        raise ValueError(f"role 为 'carla' 时 combo 必须是 null，实际是 {header['combo']!r}")
    if header["role"] == "generated" and not isinstance(header["combo"], str):
        raise ValueError(f"role 为 'generated' 时 combo 必须是控制组合名（字符串），实际是 {header['combo']!r}")
    for key in ("width", "height", "frames"):
        if not _is_int(header[key]) or header[key] <= 0:
            raise ValueError(f"{key} 必须是正整数，实际是 {header[key]!r}")
    if not _is_number(header["score_thresh"]) or not 0.0 <= header["score_thresh"] <= 1.0:
        raise ValueError(f"score_thresh 必须在 [0, 1]，实际是 {header['score_thresh']!r}")


def parse_frame(obj: Dict[str, Any], expected_frame: int, width: int, height: int) -> DetFrame:
    """校验并解析一个帧行，不合法时抛 ValueError（不带行号）。"""
    if obj.get("type") != "frame":
        raise ValueError(f"type 应为 'frame'，实际是 {obj.get('type')!r}")
    if obj.get("frame") != expected_frame or not _is_int(obj.get("frame")):
        raise ValueError(f"帧号应为 {expected_frame}（从 0 开始连续），实际是 {obj.get('frame')!r}")
    for key in ("boxes", "scores", "labels"):
        if not isinstance(obj.get(key), list):
            raise ValueError(f"{key} 必须是列表，实际是 {obj.get(key)!r}")
    boxes, scores, labels = obj["boxes"], obj["scores"], obj["labels"]
    if not len(boxes) == len(scores) == len(labels):
        raise ValueError(f"boxes / scores / labels 长度不一致：{len(boxes)} / {len(scores)} / {len(labels)}")
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        if not (isinstance(box, list) and len(box) == 4 and all(_is_number(v) for v in box)):
            raise ValueError(f"第 {i} 个框不是 4 个有限数：{box!r}")
        x1, y1, x2, y2 = box
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"第 {i} 个框不合法（需要 x2 > x1 且 y2 > y1）：{box!r}")
        if x1 < -BOX_TOL_PX or y1 < -BOX_TOL_PX or x2 > width + BOX_TOL_PX or y2 > height + BOX_TOL_PX:
            raise ValueError(f"第 {i} 个框超出图像 [0, {width}] × [0, {height}]：{box!r}"
                             f"（框应是原图分辨率；是不是缩放后才检测？）")
        if not _is_number(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"第 {i} 个分数不在 [0, 1]：{score!r}")
        if not _is_int(label) or not 1 <= label < COCO_NUM_CLASSES:
            raise ValueError(f"第 {i} 个类别 id 不是 1–{COCO_NUM_CLASSES - 1} 的整数：{label!r}")
    return DetFrame(
        frame=expected_frame,
        boxes=np.array(boxes, dtype=np.float64).reshape(-1, 4),
        scores=np.array(scores, dtype=np.float64).reshape(-1),
        labels=np.array(labels, dtype=np.int64).reshape(-1),
    )


def frame_to_json(frame: DetFrame) -> Dict[str, Any]:
    """DetFrame → 帧行的字典（write_detections 用；Colab 脚本照这个形状写）。"""
    return {"type": "frame", "frame": int(frame.frame),
            "boxes": np.asarray(frame.boxes, dtype=np.float64).reshape(-1, 4).tolist(),
            "scores": np.asarray(frame.scores, dtype=np.float64).reshape(-1).tolist(),
            "labels": [int(l) for l in np.asarray(frame.labels).reshape(-1)]}


# ---------------------------------------------------------------------------
# 文件 I/O
# ---------------------------------------------------------------------------

def read_detections(path: str) -> Tuple[Dict[str, Any], List[DetFrame]]:
    """读一个检测结果 JSONL 文件并校验，返回 (header, frames)，frames[k].frame == k。

    空行跳过（文件末尾多一个换行很常见），其余任何不合规都抛 DetectionFormatError，消息形如
    "<文件>:<行号>: <原因>"，行号从 1 开始、按文件里的物理行数。
    """
    header: Optional[Dict[str, Any]] = None
    frames: List[DetFrame] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"不是合法的 JSON：{e}") from None
                if not isinstance(obj, dict):
                    raise ValueError(f"每行应是一个 JSON 对象，实际是 {type(obj).__name__}")
                if header is None:
                    check_header(obj)
                    header = obj
                else:
                    frames.append(parse_frame(obj, len(frames), header["width"], header["height"]))
            except ValueError as e:
                raise DetectionFormatError(f"{path}:{lineno}: {e}") from None
    if header is None:
        raise DetectionFormatError(f"{path}: 文件是空的，没有文件头")
    if len(frames) != header["frames"]:
        raise DetectionFormatError(f"{path}: 文件头说有 {header['frames']} 帧，实际读到 {len(frames)} 帧")
    return header, frames


def write_detections(path: str, header: Dict[str, Any], frames: Sequence[DetFrame]) -> None:
    """按本模块的格式写文件（测试用；也是 Colab 脚本写法的参照）。写之前先按读取的规则校验，坏数据不落盘。"""
    header = dict(header, type="header")
    check_header(header)
    lines = [json.dumps(header, ensure_ascii=False)]
    for k, frame in enumerate(frames):
        obj = frame_to_json(frame)
        parse_frame(obj, k, header["width"], header["height"])   # 与读取同一套校验
        lines.append(json.dumps(obj))
    if len(frames) != header["frames"]:
        raise ValueError(f"文件头说有 {header['frames']} 帧，传入了 {len(frames)} 帧")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
