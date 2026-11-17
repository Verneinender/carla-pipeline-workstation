"""步骤 7b：把一个 Cosmos 任务（job）对应的数据帧标签变成评估用的真值框。

输入是 CARLA 采集的标签（docs/DATA_FORMAT.md 的 labels/NNNNNN.json），输出是"每个生成视频帧 k、每个评估类别"
的一组真值框和忽略标记，交给 metrics.py 去和检测器的输出配对。

几个决定：

1. 参照框用 bbox_visible（紧贴实例图可见像素的框），不用 bbox_amodal。
   检测器只能框住看得见的部分；amodal 框对细长目标偏松（行人可见框宽度约为完整框的 62%，见 DATA_FORMAT.md），
   拿它当参照会把"检测器框得对"判成 IoU 不够。
2. 框的坐标约定不做任何换算：bbox_visible 已经是连续像素坐标 [x1, y1, x2, y2]（x2 是右边界，宽 = x2 − x1；
   capture/labels.py 里是 us.max() + 1），torchvision 检测器的输出也是同一约定、同一分辨率（生成视频与数据都是
   1280×720）。分辨率是否一致由 load_job_gt 核对，不一致直接报错，而不是悄悄缩放。
3. 评估类别只有 vehicle 和 person 两个（COCO 检测器能可靠区分的粗类）。CARLA 的类别按 CARLA_TO_EVAL 归并。
4. "忽略"（ignore）而不是删除：几乎看不见的目标、两轮车，作为忽略区域留在真值里。
   落在忽略区域上的检测既不算 TP 也不算 FP，忽略真值也不计入真值总数（规则由 metrics.py 执行）。
   如果直接删除，检测器在那里正确检出的框会被判成幻觉（FP）；如果保留为普通真值，检测器漏掉它会被判成"标签失效"。

纯函数（gt_from_record、frame_arrays）只吃字典和列表，不读文件；文件 I/O 集中在 load_job、load_job_gt。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from capture.dataset import SequenceReader
from conditioning.jobs import job_name

# 评估类别。detections.py 也从这里取，保证两边是同一份。
EVAL_CLASSES: Tuple[str, ...] = ("vehicle", "person")

# CARLA 类别（capture/classes.py 的 CATEGORIES）→ 评估类别。
# 两轮车（motorcycle、bicycle）映射为 None，含义是"在 vehicle 和 person 两个类别里都作为忽略区域"：
# 我们的两轮车框包含骑手（README 的 Known limitations），而 COCO 把骑手标成单独的 person、车身标成
# bicycle / motorcycle。于是同一个目标，检测器会给出一个"人"框加一个"两轮车"框，两者的类别和范围都和我们的
# "车+人"大框对不上：当 vehicle 算会冤枉检测器漏检，当 person 算 IoU 又不够。
# 所以两轮车在两个类别里都只当忽略区域——检测器在那里检出车或人，不算对也不算错。
CARLA_TO_EVAL: Dict[str, Optional[str]] = {
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "pedestrian": "person",
    "motorcycle": None,
    "bicycle": None,
}

# 忽略原因（GtBox.ignore_reason 的取值）。一个目标同时满足多条时，只记第一条（按下面的顺序）：
# 两轮车是"类别对不上"，比"太小"更根本，先记它。
REASON_TWO_WHEELER = "two_wheeler"   # 两轮车，见 CARLA_TO_EVAL 的说明
REASON_SMALL = "small"               # 可见框高度 < min_box_h_px
REASON_FEW_PIXELS = "few_pixels"     # 可见像素数 < min_visible_px


@dataclass(frozen=True)
class GtRules:
    """真值的忽略规则。默认值的理由：

    真值里"有"、但在画面里几乎看不见的目标，检测器漏掉它说明不了"生成之后标签失效"——在 CARLA 原图上
    检测器同样找不到。把它们设成忽略区域，存活率才只反映生成造成的变化。

    - min_box_h_px = 10：可见框高度低于 10 像素即忽略。torchvision 的 Faster R-CNN（resnet50_fpn）最小的
      锚框是 32 像素（faster_rcnn.py 的 _default_anchorgen），比它小三倍的目标基本检测不到；
      KITTI 的 Moderate / Hard 难度下限是 25 像素，这里取得更宽松，只去掉"肯定检测不到"的，不替检测器挑容易的目标。
    - min_visible_px = 50：可见像素少于 50 即忽略（约一个 7×7 的方块）。框高够了但像素很少，说明是被遮挡后
      露出的碎片（比如车后露出的一条边）；从这么少的像素认出类别，不应算作对生成结果的要求。

    两个阈值都用严格小于：高度正好 10 像素、像素正好 50 个的目标保留。
    """
    min_box_h_px: float = 10.0
    min_visible_px: int = 50


@dataclass(frozen=True)
class GtBox:
    """一个评估用的真值框。坐标是连续像素坐标、原图分辨率（与 bbox_visible 相同，见模块说明第 2 条）。"""
    video_frame: int                     # 生成视频里的帧号 k（从 0 开始）
    data_frame: int                      # 对应的数据帧号 = job 的 data_frames[k]
    track_id: int                        # 跨运行稳定的目标编号（不是 CARLA actor id）
    role: Optional[str]                  # 场景实体名（cutter、walker…）；随机交通为 None
    category: str                        # CARLA 原类别：car / truck / bus / motorcycle / bicycle / pedestrian
    eval_classes: Tuple[str, ...]        # 参与哪些评估类别；两轮车是 ("vehicle", "person")，且 ignore=True
    box: Tuple[float, float, float, float]   # bbox_visible：[x1, y1, x2, y2]，像素
    ignore: bool                         # True = 忽略区域（不计入真值总数，落在上面的检测不算 TP 也不算 FP）
    ignore_reason: Optional[str]         # REASON_* 之一；不忽略时为 None
    distance_m: float                    # 框中心到自车原点的水平距离（米），之后按距离分桶用
    box_h_px: float                      # 可见框高度（像素）= y2 − y1
    visible_px: int                      # 实例图里属于这个目标的像素数
    box_fill: Optional[float]            # visible_px / 裁剪后完整框面积；完整框不在图内时为 None
    truncation: float                    # 完整框落在图像之外的比例，0–1


class FrameGt(NamedTuple):
    """一帧、一个评估类别的真值数组（metrics.py 的输入）。

    index 是"第 i 行来自 gts 列表的第几个 GtBox"：metrics 只看数组，配对结果（哪一行存活了）要靠 index
    找回 GtBox，才能按距离、按 track_id 分桶。
    """
    boxes: np.ndarray      # (N, 4) float64，[x1, y1, x2, y2] 像素
    ignore: np.ndarray     # (N,) bool
    index: np.ndarray      # (N,) int64，指向传入的 gts 列表


@dataclass(frozen=True)
class JobInfo:
    """一个 Cosmos 任务（data/cosmos_jobs/<包>/<场景>__<变体>/job.json）里评估需要的部分。"""
    name: str                            # 任务名 <场景>__<变体>（conditioning.jobs.job_name）
    scene: str
    variant: str
    source_path: str                     # 数据目录；传了 data_root 时已改写成新位置
    data_frames: Tuple[int, ...]         # 生成视频第 k 帧 = 数据帧 data_frames[k]
    width: int                           # 视频宽（像素）
    height: int                          # 视频高（像素）
    fps: float                           # 视频帧率（帧/秒）
    target_track_ids: Tuple[int, ...]    # 选窗口时依据的场景参与者
    job_path: str = field(default="")    # job.json 的路径，报错和溯源用


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

def _check_eval_class(eval_class: str) -> None:
    if eval_class not in EVAL_CLASSES:
        raise ValueError(f"未知的评估类别 {eval_class!r}，只能是 {EVAL_CLASSES}")


def gt_from_record(record: Dict[str, Any], video_frame: int, rules: GtRules = GtRules()) -> List[GtBox]:
    """一帧标签（labels/NNNNNN.json 的内容）→ 这一帧的真值框列表，顺序与 record["labels"] 相同（由近到远）。

    - bbox_visible 为 None（实例图里没有像素：在视野外或被完全遮挡）的目标不进入真值：画面里根本看不见，
      既不该要求检测器找到它，也不需要作为忽略区域。
    - 其余目标都进入真值，按 CARLA_TO_EVAL 归入评估类别，按 rules 决定是否忽略。
    - video_frame 由调用者给出（生成视频里的帧号 k）；data_frame 取 record["frame"]。
    """
    out: List[GtBox] = []
    for obj in record.get("labels", []):
        bbox = obj.get("bbox_visible")
        if bbox is None:
            continue
        category = obj["category"]
        if category not in CARLA_TO_EVAL:
            # 类别表是采集端定死的（capture/classes.py）；出现新类别说明两边不同步，宁可报错也不默默丢掉
            raise ValueError(f"数据帧 {record.get('frame')} 的 track {obj.get('track_id')} 类别 {category!r} "
                             f"不在 CARLA_TO_EVAL 里")
        eval_class = CARLA_TO_EVAL[category]
        x1, y1, x2, y2 = (float(v) for v in bbox)
        box_h_px = y2 - y1
        # bbox_visible 非空时 visible_px 一定 > 0；用 `or 0` 兜底旧数据里可能的 None
        visible_px = int(obj.get("visible_px") or 0)

        if eval_class is None:
            eval_classes: Tuple[str, ...] = EVAL_CLASSES
            reason: Optional[str] = REASON_TWO_WHEELER
        else:
            eval_classes = (eval_class,)
            if box_h_px < rules.min_box_h_px:
                reason = REASON_SMALL
            elif visible_px < rules.min_visible_px:
                reason = REASON_FEW_PIXELS
            else:
                reason = None

        box_fill = obj.get("box_fill")
        out.append(GtBox(
            video_frame=int(video_frame),
            data_frame=int(record["frame"]),
            track_id=int(obj["track_id"]),
            role=obj.get("role"),
            category=category,
            eval_classes=eval_classes,
            box=(x1, y1, x2, y2),
            ignore=reason is not None,
            ignore_reason=reason,
            distance_m=float(obj["distance"]),
            box_h_px=box_h_px,
            visible_px=visible_px,
            box_fill=None if box_fill is None else float(box_fill),
            truncation=float(obj.get("truncation", 0.0)),
        ))
    return out


def frame_arrays(gts: Sequence[GtBox], eval_class: str) -> FrameGt:
    """取一帧真值里属于某个评估类别的部分，排成 metrics.py 要的数组。

    两轮车的 eval_classes 同时含 vehicle 和 person，所以它会以 ignore=True 出现在两个类别的数组里。
    没有真值时返回形状 (0, 4) / (0,) / (0,) 的空数组（不是 None），metrics 不必特判。
    """
    _check_eval_class(eval_class)
    frames = {g.video_frame for g in gts}
    if len(frames) > 1:
        # 混了多帧的真值是调用者的错误，配对时会把别的帧的框当成这一帧的
        raise ValueError(f"frame_arrays 只接受同一帧的真值，收到了帧 {sorted(frames)}")
    rows = [i for i, g in enumerate(gts) if eval_class in g.eval_classes]
    boxes = np.array([gts[i].box for i in rows], dtype=np.float64).reshape(-1, 4)
    ignore = np.array([gts[i].ignore for i in rows], dtype=bool)
    index = np.array(rows, dtype=np.int64)
    return FrameGt(boxes=boxes, ignore=ignore, index=index)


# ---------------------------------------------------------------------------
# 文件 I/O
# ---------------------------------------------------------------------------

SUPPORTED_JOB_VERSIONS = (1,)   # conditioning/jobs.py 的 JOB_VERSION


def load_job(job_json_path: str, data_root: Optional[str] = None) -> JobInfo:
    """读 job.json，取出评估需要的字段。

    data_root：换机器时数据目录的位置会变（job.json 里 source.path 是生成任务那台机器上的绝对路径）。
    传入时把 source.path 的父目录换成 data_root，即 source_path = data_root/<source.path 的最后一级>。
    例：source.path = /home/a/data/scn/final/cut_in_0000，data_root = /mnt/scn → /mnt/scn/cut_in_0000。
    """
    with open(job_json_path, encoding="utf-8") as f:
        job = json.load(f)
    version = job.get("job_version")
    if version not in SUPPORTED_JOB_VERSIONS:
        raise ValueError(f"{job_json_path} 的 job_version 是 {version}，本代码只认识 {SUPPORTED_JOB_VERSIONS}")

    source_path = job["source"]["path"]
    if data_root is not None:
        # normpath 去掉末尾的斜杠，否则 basename 会得到空字符串
        source_path = os.path.join(data_root, os.path.basename(os.path.normpath(source_path)))

    data_frames = tuple(int(i) for i in job["frames"]["data_frames"])
    num_frames = job.get("window", {}).get("num_frames")
    if num_frames is not None and num_frames != len(data_frames):
        raise ValueError(f"{job_json_path}：window.num_frames = {num_frames}，但 data_frames 有 {len(data_frames)} 个")

    video = job["video"]
    return JobInfo(
        name=job_name(job["scene"], job["variant"]),
        scene=job["scene"],
        variant=job["variant"],
        source_path=source_path,
        data_frames=data_frames,
        width=int(video["width"]),
        height=int(video["height"]),
        fps=float(video["fps"]),
        target_track_ids=tuple(int(t) for t in job.get("window", {}).get("target_track_ids", [])),
        job_path=os.path.abspath(job_json_path),
    )


def load_job_gt(job: JobInfo, rules: GtRules = GtRules()) -> List[List[GtBox]]:
    """读一个任务对应的全部数据帧标签，返回 out[k] = 生成视频第 k 帧的真值框列表（可能为空）。

    只读 labels/*.json（SequenceReader.load_record），不读图像。
    核对两件事，不对就报错：数据的相机分辨率与视频分辨率相同（否则框需要缩放，而本模块约定不做换算）；
    每个标签文件里的 frame 字段等于期望的数据帧号。
    """
    if not os.path.isdir(job.source_path):
        raise FileNotFoundError(f"{job.name} 的数据目录不存在：{job.source_path}"
                                f"（换了机器的话，用 load_job(..., data_root=...) 指定新位置）")
    reader = SequenceReader(job.source_path)
    camera = reader.meta.get("camera", {})
    cam_wh = (camera.get("width"), camera.get("height"))
    if None not in cam_wh and cam_wh != (job.width, job.height):
        raise ValueError(f"{job.name}：数据相机分辨率 {cam_wh} 与视频分辨率 {(job.width, job.height)} 不同，"
                         f"真值框需要缩放，本模块不做这种换算")
    out: List[List[GtBox]] = []
    for k, data_frame in enumerate(job.data_frames):
        record = reader.load_record(data_frame)
        if int(record["frame"]) != data_frame:
            raise ValueError(f"{reader.path('labels', data_frame)} 里的 frame 是 {record['frame']}，应为 {data_frame}")
        out.append(gt_from_record(record, k, rules))
    return out
