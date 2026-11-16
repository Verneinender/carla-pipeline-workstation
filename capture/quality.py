"""RGB 渲染损坏检测：在采集时（和事后）发现"服务器渲染出错"的帧。

为什么需要：
  实测（2026-11-15）同一块显卡上跑两个 CARLA 服务器、GPU 利用率 100% 时，一次随机交通采集的
  第 30–59 帧 RGB 出现了品红色噪点和过曝，而同一帧的状态、深度、实例分割全都正常；原样重采一次就消失了。
  这种错误不会让程序报错，只会悄悄混进数据，所以要有一个数值指标把它找出来。

损坏帧的实际特征（与同一配置、干净重采的那一段逐帧对比）：
  - 不是条带、也不是整块：每帧 56–65% 的像素与干净帧相差超过 60 灰度级，形态是"大片泛色 + 细碎散点"
    （最大连通域几十万像素，同时有上千个 1–3 像素的小斑点）；
  - 颜色偏向品红：差异像素的色相集中在 OpenCV 色相 140–170（品红/粉），亮度中位数 205–254（过曝）；
  - 主要落在道路、建筑上——这些表面本该是灰色的；
  - 一旦出现就持续到采集结束；出现的那一帧与前一帧的平均差突然跳到 58.7（干净数据最大 20.4），
    之后的损坏帧之间反而变化不大（因为每帧都一样坏）。

据此用两个检测量（只依赖 NumPy，纯计算）：

  1. magenta_share（主指标）：min(R, B) − G ≥ 40 的像素比例，即"红和蓝都比绿高出 40 级"的品红方向像素。
     比"R>180、B>180、G<120"这种固定色块更一般：粉色泛色、暗一些的品红也能算进去。
     实测（31 段干净数据，含大雨、夜间彩色灯光、14 段场景）最大 0.41%；损坏帧最小 17.9%。
     阈值取 2%：比干净数据最大值高约 5 倍，比损坏帧最小值低约 9 倍（两者几何平均约 2.7%）。
  2. frame_jump（辅助指标）：与前一帧的平均绝对差（0–255）。用来抓"突然坏掉"的那一帧，
     对其他颜色的渲染故障也有效。干净数据最大 20.4，损坏起点 58.7，阈值取 40。
     局限：只在损坏开始时报一次；自车很快或场景剧烈变化（相机切换、闪光）时也可能超过阈值，
     所以它单独超标时报告的原因是 "frame_jump"，由使用者判断。

另外保留已验证有效的严格品红指标 strict_magenta_share（B>180、R>180、G<120，干净数据为 0，损坏帧最小 1.28%），
只作为参考数值记录，不参与判定（它比 magenta_share 弱）。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import numpy as np

MAGENTA_MARGIN = 40                 # min(R, B) − G 至少高出多少灰度级才算"品红方向"
MAGENTA_SHARE_THRESHOLD = 0.02      # 品红方向像素超过 2% 判为疑似损坏
FRAME_JUMP_THRESHOLD = 40.0         # 与前一帧的平均绝对差（0–255）超过 40 判为疑似突变


def _channels(bgr: np.ndarray):
    """H×W×3（或 ×4）的 BGR(A) uint8 → 三个 int16 通道。转有符号是为了相减时不会绕回。"""
    img = np.asarray(bgr)
    return img[..., 0].astype(np.int16), img[..., 1].astype(np.int16), img[..., 2].astype(np.int16)


def magenta_share(bgr: np.ndarray, margin: int = MAGENTA_MARGIN) -> float:
    """品红方向像素的比例：min(R, B) − G ≥ margin。"""
    b, g, r = _channels(bgr)
    return float(((np.minimum(r, b) - g) >= margin).mean())


def strict_magenta_share(bgr: np.ndarray) -> float:
    """严格的品红色块比例：B > 180、R > 180、G < 120。"""
    b, g, r = _channels(bgr)
    return float(((b > 180) & (r > 180) & (g < 120)).mean())


def frame_jump(bgr: np.ndarray, previous_bgr: Optional[np.ndarray]) -> Optional[float]:
    """与前一帧的平均绝对差（0–255，三个通道一起平均）。没有前一帧时返回 None。"""
    if previous_bgr is None:
        return None
    a = np.asarray(bgr)[..., :3].astype(np.int16)
    b = np.asarray(previous_bgr)[..., :3].astype(np.int16)
    return float(np.abs(a - b).mean())


def check_frame(bgr: np.ndarray, previous_bgr: Optional[np.ndarray] = None,
                magenta_threshold: float = MAGENTA_SHARE_THRESHOLD,
                jump_threshold: float = FRAME_JUMP_THRESHOLD) -> Dict[str, Any]:
    """检查一帧 RGB。返回各检测量、是否疑似损坏、以及原因列表。

    阈值的比较用"严格大于"：恰好等于阈值不算超标。
    """
    result = dict(
        magenta_share=magenta_share(bgr),
        strict_magenta_share=strict_magenta_share(bgr),
        frame_jump=frame_jump(bgr, previous_bgr),
    )
    reasons = []
    if result["magenta_share"] > magenta_threshold:
        reasons.append("magenta")
    if result["frame_jump"] is not None and result["frame_jump"] > jump_threshold:
        reasons.append("frame_jump")
    result["reasons"] = reasons
    result["suspect"] = bool(reasons)
    return result


def frame_ranges(indices: Iterable[int]) -> List[List[int]]:
    """把帧号列表压缩成闭区间：[3, 4, 5, 9] → [[3, 5], [9, 9]]。"""
    ranges: List[List[int]] = []
    for i in sorted(indices):
        if ranges and i == ranges[-1][1] + 1:
            ranges[-1][1] = i
        else:
            ranges.append([i, i])
    return ranges


class QualityTracker:
    """逐帧累积检测结果，最后给出写进 meta["stats"]["image_quality"] 的汇总。"""

    def __init__(self):
        self.corrupted_frames: List[int] = []
        self.max_magenta_share = 0.0
        self.max_frame_jump = 0.0

    def add(self, index: int, result: Dict[str, Any]) -> None:
        self.max_magenta_share = max(self.max_magenta_share, result["magenta_share"])
        if result["frame_jump"] is not None:
            self.max_frame_jump = max(self.max_frame_jump, result["frame_jump"])
        if result["suspect"]:
            self.corrupted_frames.append(index)

    def summary(self) -> Dict[str, Any]:
        return dict(
            corrupted_frames=list(self.corrupted_frames),          # 疑似损坏的帧号
            corrupted_ranges=frame_ranges(self.corrupted_frames),  # 同上，压缩成闭区间，便于阅读
            max_corruption_share=self.max_magenta_share,          # 全段最大的品红方向像素比例
            max_frame_jump=self.max_frame_jump,                   # 全段最大的相邻帧平均差（0–255）
            thresholds=dict(magenta_margin=MAGENTA_MARGIN, magenta_share=MAGENTA_SHARE_THRESHOLD,
                            frame_jump=FRAME_JUMP_THRESHOLD),
        )
