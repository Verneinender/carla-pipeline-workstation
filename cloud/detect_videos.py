#!/usr/bin/env python3
"""步骤 7c：在 Colab（T4）上用 COCO 预训练的 Faster R-CNN 逐帧检测视频，写成 evaluation/detections.py 约定的 JSONL。

为什么单独在云端跑：本机显卡被别的任务占满，而评估只需要检测框。检测结果是几百 KB 的文本，带回本机由
evaluation/ 算指标（本机不需要 torch）。

    python detect_videos.py --inputs /content/step7/videos /content/drive/MyDrive/cosmos_runs/run3 \\
        --out /content/drive/MyDrive/step7/detections
    python detect_videos.py --inputs videos/carla__cut_in_0000.mp4 --out det --max-frames 3     # 冒烟

按文件名识别视频（classify_video）：

    carla__<场景>.mp4              → role "carla"：送进 Cosmos 的 CARLA 原视频（主线程整理时改的名字）
    .../_controls/<场景>/rgb.mp4   → role "carla"：同一个视频在任务包里的原始位置
    <场景>__<变体>__<组合>.mp4     → role "generated"：Cosmos 生成视频（run_jobs.py 的输出文件名）
    其他一律跳过并打印原因：_controls/ 下的控制视频（edge.mp4、depth.mp4…）、Cosmos 输出目录里的控制图
    （*_control*.mp4）、名字对不上格式的文件。场景名必须是 <类型>_<4位编号>（cut_in_0000）。

输出（--out 目录）：每段视频一个 JSONL（carla__<场景>.jsonl 或 <场景>__<变体>__<组合>.jsonl），
以及 detect_summary.json（版本、GPU、每段视频的帧数与用时、跳过的文件和原因）。
已有且能通过校验、参数相同的输出默认跳过（Colab 断线后重跑接着做），--force 全部重做。

本脚本不 import 本仓库的任何模块（Colab 上没有仓库），JSONL 的写法和校验在这里重新实现一遍；
与 evaluation/detections.py 一致由 tests/test_detect_videos.py 保证（写出的文件用 read_detections 读回）。
torch、torchvision、cv2 都在函数里才 import：本机的 conda 环境没有 torch，也能 import 本文件测纯函数。

以下未在 Colab 上验证：T4 上的速度、Google Drive 挂载目录上的原子重命名（os.replace）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_VERSION = 1      # 改了输出内容（取整、字段）就加一；断点续跑时版本不同的旧输出会重做

# 检测器设置。名字写进文件头，必须与 torchvision 的构造函数名、Weights 枚举名一致（load_model 里核对）。
DETECTOR = "fasterrcnn_resnet50_fpn_v2"
WEIGHTS = "FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1"
# 算 AP 要整条 precision-recall 曲线，低分框也要留下；0.05 是 torchvision 的默认值，也是 COCO 评测的惯例
SCORE_THRESH = 0.05
DETECTIONS_PER_IMG = 100        # torchvision 默认值，也是 COCO AP 的上限（AP@100）
BOX_DECIMALS = 2                # 框坐标保留两位小数（0.01 像素），比 IoU 关心的精度高两个数量级
SCORE_DECIMALS = 6              # float32 的分数本来只有约 7 位有效数字，6 位小数基本无损，又避免 17 位的 repr
DEFAULT_BATCH_SIZE = 4          # 1280×720 在模型里缩放到 1333×750，T4 16 GB 上 fp32 推理 4 张绰绰有余

# ---- 与 evaluation/detections.py 相同的格式常量（tests/test_detect_videos.py 逐个比较，改一边必须改另一边）----
HEADER_KEYS = ("type", "video", "role", "scene", "job", "combo", "detector", "weights", "score_thresh",
               "width", "height", "frames", "torch", "torchvision", "created")
ROLES = ("generated", "carla")
COCO_NUM_CLASSES = 91           # 合法类别 id 是 1–90（0 是背景）
BOX_TOL_PX = 0.5                # 框越界容差（像素）

CONTROLS_DIRNAME = "_controls"  # conditioning/jobs.py 的 CONTROLS_DIRNAME：任务包里放 CARLA 原视频和控制视频的目录
CARLA_PREFIX = "carla__"
SUMMARY_NAME = "detect_summary.json"
TMP_SUFFIX = ".tmp"

# 场景名 = <类型>_<4位编号>（scripts/04_generate_scenarios.py 的 f"{name}_{i:04d}"），类型本身可以含下划线。
SCENE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*_\d{4}$")
# 变体名、组合名：小写字母数字，可以含单个下划线（clear_noon、edge_depth_seg、edge_auto），不能含 "__"
NAME_RE = re.compile(r"^[a-z0-9]+(?:_[a-z0-9]+)*$")

# 断点续跑时，已有输出的文件头里这些字段都与这次相同才算"已经做过"。
# video_sha256 保证是同一个视频（同名但重新生成过的视频要重做）；max_frames 保证冒烟的 3 帧结果不会被当成全量结果。
RESUME_KEYS = ("video_sha256", "role", "scene", "job", "combo", "detector", "weights", "score_thresh",
               "max_frames", "script_version")


# ---------------------------------------------------------------------------
# 纯函数：识别视频（tests/test_detect_videos.py 有测试）
# ---------------------------------------------------------------------------

def _video_info(role: str, scene: str, job: Optional[str], combo: Optional[str]) -> Dict[str, Any]:
    """识别结果。out_name 是输出 JSONL 的文件名：carla 按场景命名（原视频按场景共用），生成视频按 spec 名命名。"""
    out_name = f"{CARLA_PREFIX}{scene}.jsonl" if role == "carla" else f"{job}__{combo}.jsonl"
    return {"role": role, "scene": scene, "job": job, "combo": combo, "out_name": out_name}


def explain_video(path: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """按路径识别视频的角色。返回 (info, None) 或 (None, 跳过原因)。

    info = {"role", "scene", "job", "combo", "out_name"}，字段含义与 evaluation/detections.py 的文件头相同：
    carla 原视频的 job、combo 是 None；生成视频的 job = <场景>__<变体>，combo 是控制组合名。
    只看路径字符串，不碰文件系统。
    """
    norm = os.path.normpath(path)
    name = os.path.basename(norm)
    stem, ext = os.path.splitext(name)
    parent_dir = os.path.dirname(norm)
    parent = os.path.basename(parent_dir)
    grandparent = os.path.basename(os.path.dirname(parent_dir))
    if ext.lower() != ".mp4":
        return None, "不是 .mp4 文件"

    # 任务包里的原始位置：_controls/<场景>/ 下只有 rgb.mp4 是送进 Cosmos 的 RGB，其余都是控制视频
    if grandparent == CONTROLS_DIRNAME:
        if not SCENE_RE.match(parent):
            return None, f"{CONTROLS_DIRNAME}/ 下的目录名 {parent!r} 不是场景名（<类型>_<4位编号>）"
        if stem != "rgb":
            return None, f"{CONTROLS_DIRNAME}/{parent}/ 下的控制视频（只检测 rgb.mp4）"
        return _video_info("carla", parent, None, None), None

    # Cosmos 输出目录里的控制图（<name>_control_edge.mp4 之类）以及本地整理时的 *_control.mp4：
    # 先于"三段式"判断，否则 <场景>__<变体>__edge_control_edge 会被当成组合名 edge_control_edge 的生成视频
    if "_control" in stem:
        return None, "控制图视频（文件名含 _control），不是生成结果"

    if stem.startswith(CARLA_PREFIX):
        scene = stem[len(CARLA_PREFIX):]
        if not SCENE_RE.match(scene):
            return None, f"{CARLA_PREFIX} 后面的 {scene!r} 不是场景名（<类型>_<4位编号>）"
        return _video_info("carla", scene, None, None), None

    parts = stem.split("__")
    if len(parts) != 3:
        return None, "文件名不是 carla__<场景>.mp4 或 <场景>__<变体>__<组合>.mp4"
    scene, variant, combo = parts
    if not SCENE_RE.match(scene):
        return None, f"{scene!r} 不是场景名（<类型>_<4位编号>）"
    if not NAME_RE.match(variant):
        return None, f"变体名 {variant!r} 不合格式（小写字母数字，单个下划线分隔）"
    if not NAME_RE.match(combo):
        return None, f"组合名 {combo!r} 不合格式（小写字母数字，单个下划线分隔）"
    # run_jobs.py --model 的输出放在 outputs/<组合>__<模型>/（例如 edge__edge-distilled），文件名却与基础模型的
    # 输出完全相同。按文件名会被当成基础模型的结果，两者混在一起无法区分，所以跳过而不是默默算错。
    if parent.startswith(combo + "__"):
        return None, (f"父目录 {parent!r} 是 run_jobs.py --model 的输出，文件名与基础模型的输出相同、无法区分，"
                      f"本脚本暂不处理")
    return _video_info("generated", scene, f"{scene}__{variant}", combo), None


def classify_video(path: str) -> Optional[Dict[str, Any]]:
    """按文件名识别视频；不认识的返回 None（原因用 explain_video 取）。"""
    return explain_video(path)[0]


def resolve_duplicates(entries: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """多个视频对应同一个输出名时怎么办。entries 按输入顺序，每个含 "path"、"out_name"、"sha256"。

    - 内容相同（sha256 一致）：同一个视频出现了两次（例如 carla__<场景>.mp4 和 _controls/<场景>/rgb.mp4，
      或同一个目录给了两遍），只检测第一个。
    - 内容不同：说明有两个不同的视频都叫这个名字（例如两次 Cosmos 运行都生成了同一个 spec），
      不知道该用哪个，全部跳过并报出来，让人决定，而不是按顺序随便挑一个。
    返回 (保留的 entries，按输入顺序；跳过的 [{"path", "reason"}])。
    """
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(e["out_name"], []).append(e)
    kept: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for e in entries:
        group = groups[e["out_name"]]
        if len(group) == 1:
            kept.append(e)
        elif len({g["sha256"] for g in group}) == 1:
            if e is group[0]:
                kept.append(e)
            else:
                skipped.append({"path": e["path"], "reason": f"与 {group[0]['path']} 内容相同（sha256 一致），只检测一次"})
        else:
            others = [g["path"] for g in group if g is not e]
            skipped.append({"path": e["path"], "reason": f"与 {others} 对应同一个输出 {e['out_name']} 但内容不同，"
                                                         f"无法判断该用哪个，全部跳过"})
    return kept, skipped


def frame_count_warning(n_read: int, n_prop: int, max_frames: Optional[int]) -> Optional[str]:
    """读出的帧数与容器记录的帧数（CAP_PROP_FRAME_COUNT）对不上时返回警告文字，否则 None。

    CAP_PROP_FRAME_COUNT 是容器头里的数字，不一定准（有的编码器写错，有的视频尾部损坏）；
    文件头的 frames 用实际读出的帧数，这里只负责提醒。用了 --max-frames 时只要求读满 max_frames 帧。
    """
    if n_prop <= 0:
        return f"容器里没有帧数信息（CAP_PROP_FRAME_COUNT = {n_prop}），读出 {n_read} 帧，无法核对"
    expected = n_prop if max_frames is None else min(n_prop, max_frames)
    if n_read != expected:
        return f"读出 {n_read} 帧，但容器记录 {n_prop} 帧" + (f"（--max-frames {max_frames}）" if max_frames else "")
    return None


# ---------------------------------------------------------------------------
# 纯函数：文件头、帧行、校验（与 evaluation/detections.py 的 check_header / parse_frame 同一套规则）
# ---------------------------------------------------------------------------

def make_header(video: str, info: Dict[str, Any], width: int, height: int, frames: int,
                torch_version: str, torchvision_version: str, created: Optional[str] = None,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """构造文件头：先按 HEADER_KEYS 的顺序放必需字段，再放额外字段（read_detections 只检查必需字段，允许多出来的）。"""
    header: Dict[str, Any] = {
        "type": "header", "video": video, "role": info["role"], "scene": info["scene"],
        "job": info["job"], "combo": info["combo"],
        "detector": DETECTOR, "weights": WEIGHTS, "score_thresh": SCORE_THRESH,
        "width": int(width), "height": int(height), "frames": int(frames),
        "torch": str(torch_version), "torchvision": str(torchvision_version),
        "created": created or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for key, value in (extra or {}).items():
        if key in header:
            raise ValueError(f"额外字段 {key!r} 与必需字段重名")
        header[key] = value
    return header


def frame_record(k: int, boxes: Sequence[Sequence[float]], scores: Sequence[float], labels: Sequence[int],
                 width: int, height: int) -> Tuple[Dict[str, Any], int]:
    """一帧的检测输出（torchvision 的 boxes / scores / labels 转成的 Python 列表）→ (帧行字典, 去掉的框数)。

    坐标：torchvision 输出就是原图分辨率的连续像素坐标 [x1, y1, x2, y2]（x2 是右边界），这里不做任何换算，只
    1) 取两位小数；
    2) 把浮点误差造成的轻微越界拉回图内：模型在缩放后的图（1280×720 → 1333×750）上裁框，再乘 1280/1333 缩回，
       float32 下右边界可能是 1280.0001。越界超过 BOX_TOL_PX 说明分辨率搞错了（例如缩放后才检测），直接报错，
       不能拉回去掩盖；
    3) 取整后宽或高变成 0 的框去掉（torchvision 只去掉边长 < 0.01 像素的框，缩回原图后可能小于 0.005，
       两位小数下就成了 x2 == x1，read_detections 会拒收）。返回值里的计数写进文件头，平时应为 0。
    """
    if not len(boxes) == len(scores) == len(labels):
        raise ValueError(f"第 {k} 帧 boxes / scores / labels 长度不一致：{len(boxes)} / {len(scores)} / {len(labels)}")
    out_boxes: List[List[float]] = []
    out_scores: List[float] = []
    out_labels: List[int] = []
    dropped = 0
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        coords = []
        for v, limit in zip(box, (width, height, width, height)):
            v = float(v)
            if not (-BOX_TOL_PX <= v <= limit + BOX_TOL_PX):
                raise ValueError(f"第 {k} 帧第 {i} 个框 {list(box)} 超出图像 [0, {width}] × [0, {height}]"
                                 f"（框应是原图分辨率；是不是缩放后才检测？）")
            coords.append(round(min(max(v, 0.0), float(limit)), BOX_DECIMALS))
        x1, y1, x2, y2 = coords
        if not (x2 > x1 and y2 > y1):
            dropped += 1
            continue
        out_boxes.append(coords)
        out_scores.append(round(float(score), SCORE_DECIMALS))
        out_labels.append(int(label))
    return {"type": "frame", "frame": int(k), "boxes": out_boxes, "scores": out_scores, "labels": out_labels}, dropped


def _is_number(v: Any) -> bool:
    # bool 是 int 的子类，JSON 里的 true 不能当数字
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def check_header(header: Dict[str, Any]) -> None:
    """校验文件头，规则与 evaluation/detections.py 的 check_header 相同。不合法时抛 ValueError。"""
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
        raise ValueError(f"role 为 'carla' 时 job 必须是 null，实际是 {header['job']!r}")
    if header["role"] == "generated" and not (isinstance(header["job"], str)
                                              and header["job"].startswith(header["scene"] + "__")):
        raise ValueError(f"role 为 'generated' 时 job 必须以 '{header['scene']}__' 开头，实际是 {header['job']!r}")
    if header["role"] == "carla" and header["combo"] is not None:
        raise ValueError(f"role 为 'carla' 时 combo 必须是 null，实际是 {header['combo']!r}")
    if header["role"] == "generated" and not isinstance(header["combo"], str):
        raise ValueError(f"role 为 'generated' 时 combo 必须是字符串，实际是 {header['combo']!r}")
    for key in ("width", "height", "frames"):
        if not _is_int(header[key]) or header[key] <= 0:
            raise ValueError(f"{key} 必须是正整数，实际是 {header[key]!r}")
    if not _is_number(header["score_thresh"]) or not 0.0 <= header["score_thresh"] <= 1.0:
        raise ValueError(f"score_thresh 必须在 [0, 1]，实际是 {header['score_thresh']!r}")


def check_frame(obj: Dict[str, Any], expected_frame: int, width: int, height: int) -> None:
    """校验一个帧行，规则与 evaluation/detections.py 的 parse_frame 相同。不合法时抛 ValueError。"""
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
            raise ValueError(f"第 {i} 个框超出图像 [0, {width}] × [0, {height}]：{box!r}")
        if not _is_number(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"第 {i} 个分数不在 [0, 1]：{score!r}")
        if not _is_int(label) or not 1 <= label < COCO_NUM_CLASSES:
            raise ValueError(f"第 {i} 个类别 id 不是 1–{COCO_NUM_CLASSES - 1} 的整数：{label!r}")


def resume_ok(existing: Dict[str, Any], wanted: Dict[str, Any]) -> bool:
    """已有输出的文件头 existing 与这次要写的 wanted 在 RESUME_KEYS 上都相同，才能跳过不重做。"""
    return all(existing.get(k) == wanted.get(k) for k in RESUME_KEYS)


# ---------------------------------------------------------------------------
# 文件 I/O（不需要 torch）
# ---------------------------------------------------------------------------

def read_checked(path: str) -> Dict[str, Any]:
    """读一个检测结果 JSONL 并按与 read_detections 相同的规则校验，返回文件头。不合规抛 ValueError（带行号）。"""
    header: Optional[Dict[str, Any]] = None
    n_frames = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"每行应是一个 JSON 对象，实际是 {type(obj).__name__}")
                if header is None:
                    check_header(obj)
                    header = obj
                else:
                    check_frame(obj, n_frames, header["width"], header["height"])
                    n_frames += 1
            except ValueError as e:      # json.JSONDecodeError 也是 ValueError
                raise ValueError(f"{path}:{lineno}: {e}") from None
    if header is None:
        raise ValueError(f"{path}: 文件是空的，没有文件头")
    if n_frames != header["frames"]:
        raise ValueError(f"{path}: 文件头说有 {header['frames']} 帧，实际读到 {n_frames} 帧")
    return header


def write_detections_atomic(path: str, header: Dict[str, Any], frames: Sequence[Dict[str, Any]]) -> None:
    """先校验，再写到 <path>.tmp、从磁盘读回校验一遍，最后 os.replace 成正式文件名。

    为什么这样做：Colab 随时可能断线。直接写正式文件的话，断在中途会留下半个文件，下次续跑时还得分辨它；
    rename 在同一目录内是原子的，正式文件名下要么没有文件，要么是完整、通过校验的文件。
    """
    check_header(header)
    if len(frames) != header["frames"]:
        raise ValueError(f"文件头说有 {header['frames']} 帧，传入了 {len(frames)} 帧")
    for k, obj in enumerate(frames):
        check_frame(obj, k, header["width"], header["height"])
    tmp = path + TMP_SUFFIX
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
            for obj in frames:
                # 帧行用紧凑分隔符：几千个数字，省掉空格能小 15% 左右
                f.write(json.dumps(obj, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        read_checked(tmp)       # 落盘的内容本身也要能通过校验
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_json_atomic(path: str, obj: Any) -> None:
    tmp = path + TMP_SUFFIX
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def find_videos(inputs: Iterable[str]) -> Tuple[List[str], List[Dict[str, str]]]:
    """展开 --inputs：文件原样保留；目录递归找 .mp4（排序，保证每次顺序相同）；不存在的记下来，不报错退出。

    不存在不算错：README 里的命令把"这次 Cosmos 输出的目录"也写进了输入，那次还没跑时目录就不存在。
    """
    paths: List[str] = []
    missing: List[Dict[str, str]] = []
    for inp in inputs:
        if os.path.isfile(inp):
            paths.append(inp)
        elif os.path.isdir(inp):
            for root, dirs, files in os.walk(inp):
                dirs.sort()
                paths.extend(os.path.join(root, f) for f in sorted(files) if f.lower().endswith(".mp4"))
        else:
            missing.append({"path": inp, "reason": "不存在（不是文件也不是目录）"})
    return paths, missing


# ---------------------------------------------------------------------------
# torch / cv2（只在真正检测时 import）
# ---------------------------------------------------------------------------

def import_runtime() -> Tuple[Any, Any, Any]:
    """懒加载 torch、torchvision、cv2。放在函数里：本机测试环境没有 torch，import 本文件不能失败。"""
    try:
        import cv2
        import torch
        import torchvision
    except ImportError as e:
        raise SystemExit(f"缺少依赖：{e}。Colab 自带 torch、torchvision、opencv；本机要另外准备一个有它们的环境。")
    return torch, torchvision, cv2


def configure_torch(torch: Any) -> None:
    """推理全程 fp32、尽量可复现：比速度更重要（几百到几千帧，T4 上不在乎慢一点）。

    - cudnn.benchmark = False：benchmark 会按实测耗时挑卷积算法，不同算法的舍入不同，两次运行结果可能差一点；
    - cudnn.deterministic = True：只用确定性的卷积算法；
    - 关掉 TF32：Ampere 及以后的卡（A100、L4）默认用 TF32 做卷积，等于悄悄降精度；T4（Turing）没有 TF32，
      这里关掉是为了换卡时结果仍是 fp32。用 try 包起来：这些开关在不同 torch 版本里可能被弃用或改名。
    """
    for obj, attr, value in ((torch.backends.cudnn, "benchmark", False),
                             (torch.backends.cudnn, "deterministic", True),
                             (torch.backends.cudnn, "allow_tf32", False),
                             (torch.backends.cuda.matmul, "allow_tf32", False)):
        try:
            setattr(obj, attr, value)
        except Exception as e:      # noqa: BLE001  某个版本没有这个开关就算了，打印出来
            print(f"警告：设置 {attr} = {value} 失败：{e!r}", flush=True)


def load_model(torch: Any, device: str) -> Tuple[Any, Any]:
    """构造 Faster R-CNN v2 + COCO 权重，返回 (model, preprocess)。

    preprocess 用 Weights 枚举自带的 transforms()：torchvision 的 ObjectDetection 预设只做一件事——
    uint8 [0, 255] → float [0, 1]（transforms/_presets.py，本机核对的是 0.29.2）。减均值除方差、缩放到短边 800
    （长边不超过 1333）都在模型内部的 GeneralizedRCNNTransform 里做，输出的框会被缩放回输入分辨率。
    """
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    name = f"{type(weights).__name__}.{weights.name}"
    if name != WEIGHTS or fasterrcnn_resnet50_fpn_v2.__name__ != DETECTOR:
        raise RuntimeError(f"权重或模型名与文件头常量不一致：{name} / {fasterrcnn_resnet50_fpn_v2.__name__}")
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=SCORE_THRESH,
                                       box_detections_per_img=DETECTIONS_PER_IMG)
    model.eval().to(device)
    return model, weights.transforms()


def detect_video(path: str, model: Any, preprocess: Any, device: str, batch_size: int,
                 max_frames: Optional[int], torch: Any, cv2: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """逐帧检测一段视频，返回 (帧行列表, 统计)。帧 k = cv2 顺序解码出的第 k 帧（从 0 开始）。

    用 cv2.VideoCapture 顺序读，不用 torchvision.io.read_video：后者在新版 torchvision 里已弃用视频解码，
    而且会把整段视频一次读进内存。cv2 给的是 BGR，模型要 RGB。
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("cv2.VideoCapture 打不开这个视频")
    n_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_prop = float(cap.get(cv2.CAP_PROP_FPS))
    size_prop = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    frames: List[Dict[str, Any]] = []
    size: Optional[Tuple[int, int]] = None      # (宽, 高)，像素，取自实际解码出的第一帧
    batch: List[Any] = []
    stats = {"boxes_dropped": 0, "n_dets": 0}

    def run_batch() -> None:
        with torch.inference_mode():
            # uint8 先搬到设备上再转 float：传输量是 float32 的四分之一
            outputs = model([preprocess(t.to(device)) for t in batch])
        for out in outputs:
            rec, dropped = frame_record(len(frames), out["boxes"].cpu().tolist(), out["scores"].cpu().tolist(),
                                        out["labels"].cpu().tolist(), size[0], size[1])
            frames.append(rec)
            stats["boxes_dropped"] += dropped
            stats["n_dets"] += len(rec["labels"])
        batch.clear()

    t0 = time.time()
    n_read = 0
    try:
        while max_frames is None or n_read < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            h, w = bgr.shape[:2]
            if size is None:
                size = (w, h)
            elif (w, h) != size:
                raise RuntimeError(f"第 {n_read} 帧的尺寸 {w}×{h} 与第 0 帧 {size[0]}×{size[1]} 不同")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            batch.append(torch.from_numpy(rgb).permute(2, 0, 1))     # (H, W, 3) uint8 → (3, H, W)
            n_read += 1
            if len(batch) == batch_size:
                run_batch()
            if n_read % 25 == 0:
                print(f"    {n_read} 帧，{time.time() - t0:.1f} 秒", flush=True)
        if batch:
            run_batch()
    finally:
        cap.release()
    elapsed = time.time() - t0
    if n_read == 0:
        raise RuntimeError("一帧也没有读出来")
    if size != size_prop:
        print(f"  警告：解码出的尺寸 {size} 与容器记录的 {size_prop} 不同，以解码出的为准", flush=True)
    warning = frame_count_warning(n_read, n_prop, max_frames)
    if warning:
        print(f"  警告：{warning}", flush=True)
    stats.update({"frames": n_read, "width": size[0], "height": size[1], "frame_count_prop": n_prop,
                  "video_fps": fps_prop, "elapsed_s": round(elapsed, 2),
                  "infer_fps": round(n_read / elapsed, 3) if elapsed > 0 else None,
                  "mean_dets_per_frame": round(stats["n_dets"] / n_read, 2),
                  "frame_count_warning": warning})
    return frames, stats


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", required=True, help="目录（递归找 .mp4）或视频文件，可以给多个；不存在的会提示并跳过")
    ap.add_argument("--out", required=True, help="输出目录：每段视频一个 .jsonl，外加 detect_summary.json")
    ap.add_argument("--force", action="store_true", help="已有合格输出也重做（默认跳过，用于断线后续跑）")
    ap.add_argument("--max-frames", type=int, default=None, help="每段只检测前 N 帧（冒烟用）")
    ap.add_argument("--device", default=None, help="cuda / cuda:0 / cpu；默认有 CUDA 就用 CUDA")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help=f"一次送进模型的帧数（默认 {DEFAULT_BATCH_SIZE}）")
    args = ap.parse_args(argv)
    if args.max_frames is not None and args.max_frames <= 0:
        ap.error("--max-frames 必须是正整数")
    if args.batch_size <= 0:
        ap.error("--batch-size 必须是正整数")

    t_start = time.time()
    torch, torchvision, cv2 = import_runtime()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(torch.device(device)) if device.startswith("cuda") else None
    env = {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
           "cv2": cv2.__version__, "cuda": torch.version.cuda, "device": device, "gpu": gpu}
    print("环境：" + "，".join(f"{k} {v}" for k, v in env.items()), flush=True)
    if device == "cpu":
        print("警告：在 CPU 上跑，每帧要几秒；Colab 上请在"
              "「代码执行程序 → 更改运行时类型」里选 T4 GPU", flush=True)
    configure_torch(torch)

    # 1. 找视频、识别角色、去重
    paths, missing = find_videos(args.inputs)
    for m in missing:
        print(f"输入 {m['path']} {m['reason']}，跳过（如果这批视频还没生成，可以忽略）", flush=True)
    skipped: List[Dict[str, str]] = []
    entries: List[Dict[str, Any]] = []
    for p in paths:
        info, reason = explain_video(p)
        if info is None:
            skipped.append({"path": p, "reason": reason})
            continue
        entries.append(dict(info, path=p, sha256=sha256_file(p)))
    entries, dup_skipped = resolve_duplicates(entries)
    skipped.extend(dup_skipped)
    for s in skipped:
        print(f"跳过 {s['path']}：{s['reason']}", flush=True)
    if not entries:
        print(f"没有找到可检测的视频（输入：{args.inputs}）", file=sys.stderr)
        return 2
    print(f"共 {len(entries)} 段视频要处理", flush=True)

    os.makedirs(args.out, exist_ok=True)
    summary: Dict[str, Any] = {
        "script": "detect_videos.py", "script_version": SCRIPT_VERSION,
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detector": DETECTOR, "weights": WEIGHTS, "score_thresh": SCORE_THRESH,
        "detections_per_img": DETECTIONS_PER_IMG, **env,
        "args": {"inputs": args.inputs, "out": args.out, "force": args.force, "max_frames": args.max_frames,
                 "batch_size": args.batch_size},
        "videos": [], "skipped": skipped, "missing_inputs": missing,
    }
    summary_path = os.path.join(args.out, SUMMARY_NAME)

    # 2. 逐段检测。模型等真有要做的视频才加载（全部续跑跳过时不用下载权重）
    model = preprocess = None
    n_fail = 0
    for i, e in enumerate(entries, start=1):
        out_path = os.path.join(args.out, e["out_name"])
        tag = f"[{i}/{len(entries)}] {e['path']} → {e['out_name']}"
        rec: Dict[str, Any] = {k: e[k] for k in ("path", "out_name", "role", "scene", "job", "combo", "sha256")}
        wanted = {"video_sha256": e["sha256"], "role": e["role"], "scene": e["scene"], "job": e["job"],
                  "combo": e["combo"], "detector": DETECTOR, "weights": WEIGHTS, "score_thresh": SCORE_THRESH,
                  "max_frames": args.max_frames, "script_version": SCRIPT_VERSION}
        note = ""
        if os.path.exists(out_path) and not args.force:
            try:
                old = read_checked(out_path)
            except (OSError, ValueError) as err:
                old = None
                note = f"：已有输出但读不了或不合格式，重做（{err}）"
            if old is not None and resume_ok(old, wanted):
                print(f"{tag}：已有输出，跳过（--force 重做）", flush=True)
                rec.update(status="existing", frames=old["frames"], elapsed_s=old.get("elapsed_s"))
                summary["videos"].append(rec)
                write_json_atomic(summary_path, summary)
                continue
            if old is not None:
                diff = [k for k in RESUME_KEYS if old.get(k) != wanted.get(k)]
                note = f"：已有输出但 {diff} 与这次不同，重做"

        print(f"{tag}{note}", flush=True)
        try:
            if model is None:
                t_load = time.time()
                model, preprocess = load_model(torch, device)
                print(f"  模型加载 {time.time() - t_load:.1f} 秒", flush=True)
            frames, stats = detect_video(e["path"], model, preprocess, device, args.batch_size, args.max_frames,
                                         torch, cv2)
            extra = {"video_path": e["path"], "video_sha256": e["sha256"], "video_fps": stats["video_fps"],
                     "frame_count_prop": stats["frame_count_prop"], "max_frames": args.max_frames,
                     "detections_per_img": DETECTIONS_PER_IMG, "boxes_dropped": stats["boxes_dropped"],
                     "device": device, "gpu": gpu, "cuda": env["cuda"], "batch_size": args.batch_size,
                     "elapsed_s": stats["elapsed_s"], "infer_fps": stats["infer_fps"],
                     "mean_dets_per_frame": stats["mean_dets_per_frame"], "script_version": SCRIPT_VERSION}
            # video 写规范名（carla__<场景>.mp4 / <场景>__<变体>__<组合>.mp4），与输出文件名一一对应：
            # 本机的评估命令按这个名字去 data/step7/videos/ 找视频画失败样例。真实路径另记在 video_path 里，
            # 这样 _controls/<场景>/rgb.mp4 和 carla__<场景>.mp4 这两个位置产出的文件头完全一样。
            canonical_video = os.path.splitext(e["out_name"])[0] + ".mp4"
            header = make_header(canonical_video, e, stats["width"], stats["height"], stats["frames"],
                                 torch.__version__, torchvision.__version__, extra=extra)
            write_detections_atomic(out_path, header, frames)
        except Exception as err:        # noqa: BLE001  一段失败不影响其余各段，最后统一报告
            n_fail += 1
            print(f"  失败：{err!r}", flush=True)
            rec.update(status="failed", error=repr(err))
        else:
            print(f"  {stats['frames']} 帧，用时 {stats['elapsed_s']:.1f} 秒，{stats['infer_fps']:.2f} 帧/秒，"
                  f"平均每帧 {stats['mean_dets_per_frame']} 个检测（分数 > {SCORE_THRESH}）"
                  + (f"，取整后去掉 {stats['boxes_dropped']} 个退化框" if stats["boxes_dropped"] else ""), flush=True)
            rec.update(status="done", **{k: stats[k] for k in ("frames", "width", "height", "elapsed_s", "infer_fps",
                                                               "mean_dets_per_frame", "boxes_dropped",
                                                               "frame_count_warning")})
        summary["videos"].append(rec)
        # 每段写一次：中途断线时也能看到做完了哪些
        write_json_atomic(summary_path, summary)

    summary["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    write_json_atomic(summary_path, summary)
    counts = {s: sum(v["status"] == s for v in summary["videos"]) for s in ("done", "existing", "failed")}
    print(f"完成：新检测 {counts['done']} 段，已有跳过 {counts['existing']} 段，失败 {counts['failed']} 段，"
          f"不认识或重复的文件 {len(skipped)} 个；汇总在 {summary_path}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
