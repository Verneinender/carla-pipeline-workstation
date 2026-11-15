"""CARLA 传感器图像的像素解码。

CARLA 的相机回调给出的是 BGRA 四通道的 uint8 数组（注意顺序是 B、G、R、A）。
深度图和实例分割图并不是给人看的"颜色"，而是把数值拆进了几个通道。

这两个解码的字节顺序都在 CARLA 0.9.16 里实测验证过：
  - 深度：用已知的相机离地高度反算地面深度，与解码结果吻合；
  - 实例：解码出的编号与对应 actor 的 id 一致。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

DEPTH_FAR_M = 1000.0  # CARLA 深度图的量程：编码值 1.0 对应 1000 米


def decode_depth(depth_bgra: np.ndarray) -> np.ndarray:
    """深度图 → 以米为单位的 float32 数组（H×W）。

    CARLA 把一个 24 位整数拆成三个字节：R 是最低位，G 是中间位，B 是最高位。
        归一化深度 = (R + G·256 + B·65536) / (256³ − 1)
        深度(米)   = 归一化深度 × 1000

    得到的是"到相机平面的垂直距离"（即光学坐标系的 z），不是到相机光心的直线距离。
    图像边缘的像素，这两者相差可达 30% 以上，用错会让远离中心的目标距离偏小。
    """
    b = depth_bgra[..., 0].astype(np.float64)
    g = depth_bgra[..., 1].astype(np.float64)
    r = depth_bgra[..., 2].astype(np.float64)
    normalized = (r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1.0)
    return (normalized * DEPTH_FAR_M).astype(np.float32)


def decode_instance(inst_bgra: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """实例分割图 → (语义标签图, actor 编号图)，都是 H×W。

    R 通道是语义标签（12 = 行人，14 = 轿车 ……）。
    G 和 B 合起来是物体编号：G 是低位，B 是高位，即 编号 = G + B·256。
    对于车辆和行人，这个编号就是 actor.id（只保留了低 16 位）。
    地图里的静态物体也有编号，但它们不是 actor，编号对不上任何 actor.id。
    """
    tag = inst_bgra[..., 2].astype(np.uint8)
    actor_id = inst_bgra[..., 1].astype(np.int32) + inst_bgra[..., 0].astype(np.int32) * 256
    return tag, actor_id
