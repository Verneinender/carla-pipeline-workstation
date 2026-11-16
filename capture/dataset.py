"""数据集的写入与读取。格式的完整说明见 docs/DATA_FORMAT.md。

一段数据（一个 sequence）的目录结构：

    <root>/
      meta.json              整段不变的信息：配置、天气、内外参、类别表、CARLA 版本
      rgb/000000.png         彩色图（BGR 顺序，OpenCV 的默认）
      depth/000000.png       深度，按 CARLA 的原始三字节编码保存
      instance/000000.png    实例分割，按 CARLA 的原始编码保存（语义标签 + actor 编号）
      lidar/000000.npz       语义 LiDAR 点云
      labels/000000.json     这一帧的位姿和全部真值
      preview.mp4            可选：画了真值框的预览视频

三个设计决定：

1. 深度和实例分割保存"原始编码"而不是解码后的数值。
   原始编码是 3 个 uint8 通道，PNG 可以无损保存，一个比特都不丢。
   如果先解码成米再存，要么用浮点格式（文件大、通用工具打不开），要么量化成
   16 位整数（丢精度）。读的时候再调用 decode.py 解码，写和读用的是同一份解码代码。

2. 每种模态一个目录、文件名是 6 位帧号。
   这样用 ffmpeg 或 OpenCV 把某一种模态拼成视频只需要一个通配符（rgb/%06d.png），
   步骤 5 做控制视频时正好用得上。

3. 写入和读取放在同一个文件里，并且有"写入再读回必须完全一致"的单元测试。
   数据格式出错往往很隐蔽（通道顺序、数据类型、坐标约定），最可靠的防线是来回测一遍。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .classes import DYNAMIC_TAGS
from .decode import decode_depth, decode_instance

# 格式版本。2 相对 1 新增了场景相关字段（见 docs/DATA_FORMAT.md 的"版本历史"）：
#   meta.json：scenario；actors[*].role
#   labels/NNNNNN.json：scenario_status；labels[*].role
# 写入总是用最新版本；读取兼容所有列出的旧版本，旧数据里缺的字段按 None 补齐，
# 这样下游代码只需面对一种形状，不必到处判断版本。
FORMAT_VERSION = 2
READABLE_VERSIONS = (1, 2)
MODALITIES = ("rgb", "depth", "instance", "lidar", "labels")
# PNG 压缩级别 0–9。级别只影响文件大小和写入速度，不影响内容（PNG 永远无损）。
# 取 1：写得快，文件比级别 9 大一些，对采集速度更友好。
_PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 1]


def frame_name(index: int) -> str:
    return f"{index:06d}"


@dataclass
class Frame:
    """读回来的一帧。图像已经解码成可以直接用的数组。"""
    index: int
    rgb: np.ndarray                  # H×W×3，uint8，BGR
    depth_m: np.ndarray              # H×W，float32，到相机平面的距离（米）
    semantic: np.ndarray             # H×W，uint8，CARLA 语义标签
    actor_id: np.ndarray             # H×W，int32，actor 编号（低 16 位）
    lidar: Optional[Dict[str, np.ndarray]]   # xyz / cos / actor_id / tag；没有 LiDAR 时为 None
    record: Dict[str, Any]           # labels/NNNNNN.json 的全部内容

    @property
    def labels(self) -> List[Dict[str, Any]]:
        return self.record["labels"]


class SequenceWriter:
    """把一段采集逐帧写到磁盘。"""

    def __init__(self, root: str, with_lidar: bool = True):
        self.root = root
        self.with_lidar = with_lidar
        for name in MODALITIES:
            if name == "lidar" and not with_lidar:
                continue
            os.makedirs(os.path.join(root, name), exist_ok=True)

    def write_meta(self, meta: Dict[str, Any]) -> None:
        meta = dict(meta, format_version=FORMAT_VERSION)
        with open(os.path.join(self.root, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def write_frame(
        self,
        index: int,
        rgb_bgra: np.ndarray,
        depth_bgra: np.ndarray,
        instance_bgra: np.ndarray,
        record: Dict[str, Any],
        lidar: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """写一帧。三张图传入的都是 CARLA 回调给出的 H×W×4（BGRA）数组。

        第 4 个通道（A，透明度）恒为 255，不携带信息，所以只保存前 3 个通道。
        """
        name = frame_name(index)
        for modality, image in (("rgb", rgb_bgra), ("depth", depth_bgra), ("instance", instance_bgra)):
            path = os.path.join(self.root, modality, name + ".png")
            # ascontiguousarray：切片 [..., :3] 得到的是"视图"，OpenCV 写文件需要连续内存
            if not cv2.imwrite(path, np.ascontiguousarray(image[..., :3]), _PNG_PARAMS):
                raise IOError(f"写入失败：{path}")
        if self.with_lidar and lidar is not None:
            np.savez_compressed(os.path.join(self.root, "lidar", name + ".npz"), **lidar)
        with open(os.path.join(self.root, "labels", name + ".json"), "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)


def upgrade_meta(meta: Dict[str, Any]) -> Dict[str, Any]:
    """把旧版本的 meta 补成最新的形状（就地修改并返回）。版本 1 没有场景，缺的字段一律为 None。

    只补缺失的键，不改已有的值，所以对最新版本的数据调用也是安全的（什么都不变）。
    meta["format_version"] 保持文件里的原值，读的人仍然能知道数据原本是哪个版本。
    """
    meta.setdefault("scenario", None)
    for actor in meta.get("actors", []):
        actor.setdefault("role", None)
    return meta


def upgrade_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """把旧版本的一帧记录补成最新的形状（就地修改并返回）。"""
    record.setdefault("scenario_status", None)
    for label in record.get("labels", []):
        label.setdefault("role", None)
    return record


class SequenceReader:
    """读取一段采集。"""

    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "meta.json"), encoding="utf-8") as f:
            self.meta: Dict[str, Any] = json.load(f)
        self.format_version = self.meta.get("format_version")
        if self.format_version not in READABLE_VERSIONS:
            raise ValueError(f"{root} 的格式版本是 {self.format_version}，本代码只认识 {READABLE_VERSIONS}")
        # 只对旧版本补字段：版本 2 的文件本来就该有这些字段，不替它掩盖写入端的遗漏
        self._needs_upgrade = self.format_version < FORMAT_VERSION
        if self._needs_upgrade:
            upgrade_meta(self.meta)
        names = sorted(n[:-5] for n in os.listdir(os.path.join(root, "labels")) if n.endswith(".json"))
        self.indices = [int(n) for n in names]

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def intrinsics(self) -> np.ndarray:
        return np.array(self.meta["camera"]["intrinsics"])

    def track_id_image(self, frame: "Frame") -> np.ndarray:
        """把实例图里的 actor 编号换成跨运行稳定的 track_id（H×W，int32）。

        实例图里存的是本次运行的 actor id，两次运行不可比。这里用 meta.json 里的对照表换成
        track_id：自车为 0，其他交通参与者从 1 开始；不属于任何已知 actor 的像素是 -1。
        """
        lookup = np.full(65536, -1, dtype=np.int32)       # 图像里的编号只有 16 位，直接用数组当查找表
        for actor in self.meta.get("actors", []):
            lookup[actor["actor_id"] & 0xFFFF] = actor["track_id"]
        track = lookup[frame.actor_id]
        # 只有语义上是车或人的像素才有 track_id；背景物体的编号可能碰巧与某个 actor 的低 16 位相同
        track[~np.isin(frame.semantic, DYNAMIC_TAGS)] = -1
        return track

    def path(self, modality: str, index: int) -> str:
        ext = {"lidar": ".npz", "labels": ".json"}.get(modality, ".png")
        return os.path.join(self.root, modality, frame_name(index) + ext)

    def load_record(self, index: int) -> Dict[str, Any]:
        """只读位姿和真值（不读图像），比 load_frame 快得多，统计时用。"""
        with open(self.path("labels", index), encoding="utf-8") as f:
            record = json.load(f)
        return upgrade_record(record) if self._needs_upgrade else record

    def load_raw(self, modality: str, index: int) -> np.ndarray:
        """读某种图像模态的原始 3 通道数组（未解码）。比较两段数据是否逐比特相同时用。"""
        image = cv2.imread(self.path(modality, index), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"读取失败：{self.path(modality, index)}")
        return image

    def load_frame(self, index: int) -> Frame:
        rgb = self.load_raw("rgb", index)
        depth_m = decode_depth(self.load_raw("depth", index))
        semantic, actor_id = decode_instance(self.load_raw("instance", index))
        lidar = None
        lidar_path = self.path("lidar", index)
        if os.path.exists(lidar_path):
            with np.load(lidar_path) as data:
                lidar = {key: data[key] for key in data.files}
        return Frame(index=index, rgb=rgb, depth_m=depth_m, semantic=semantic, actor_id=actor_id,
                     lidar=lidar, record=self.load_record(index))
