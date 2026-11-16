"""比较两段采集，量化"可复现"到什么程度。

复现性分两层，必须分开度量：

  状态层：每一帧里自车和每个目标的位置是否相同。
          这一层由仿真的确定性决定（种子、固定步长、重新加载地图）。
  图像层：渲染出的像素是否相同。
          即使状态完全相同，渲染里的时间抗锯齿、雨滴粒子、植被摆动也会带来差异。

只说"可以复现"是不够的。本模块给出每一层的具体数字，由使用数据的人判断够不够用。

目标按 track_id 配对，而不是按 CARLA 的 actor id：actor id 在两次运行之间不相同
（服务器里一直累加）。第一版按 actor id 配对，结果一个目标都没配上，"最大位置差 0"
其实是空比较 —— 这个教训写在这里，提醒以后比较前先确认"配上了多少对"。

本模块是纯计算（只依赖 NumPy 和 dataset.py），可以用合成数据做单元测试。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np

from .classes import TAG_NAMES
from .dataset import SequenceReader

DEPTH_TOLERANCE_M = 0.01      # 深度相差超过 1 厘米才算"不同"


def image_difference(a: np.ndarray, b: np.ndarray, threshold: int = 2) -> Dict[str, float]:
    """两张同尺寸 uint8 图像的差异。

    返回
        mean_abs_diff        平均绝对差（0–255 的灰度级）
        share_over_threshold 至少一个通道的差超过 threshold 的像素比例
        share_identical      所有通道完全相同的像素比例
    """
    # 先转成有符号整数再相减：uint8 直接相减会"绕回"，3 - 5 会得到 254 而不是 -2
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    per_pixel_max = diff.reshape(diff.shape[0], diff.shape[1], -1).max(axis=2)
    return dict(
        mean_abs_diff=float(diff.mean()),
        share_over_threshold=float((per_pixel_max > threshold).mean()),
        share_identical=float((per_pixel_max == 0).mean()),
    )


def depth_difference(depth_a_m: np.ndarray, depth_b_m: np.ndarray, semantic: np.ndarray,
                     tolerance_m: float = DEPTH_TOLERANCE_M) -> Dict[str, Any]:
    """两张深度图（单位：米）的差异，以及差异落在哪些语义类别上。

    比较解码后的米，而不是原始的三个字节：原始字节是一个 24 位数的三段，
    最高位那段差 1 相当于差 3.9 米，最低位那段差 1 只相当于 0.06 毫米，直接比字节没有物理意义。

    按语义类别统计差异像素，是为了回答"差异从哪来"：如果几乎全在植被上，那就是树叶在动。
    """
    different = np.abs(depth_a_m - depth_b_m) > tolerance_m
    tags, counts = np.unique(semantic[different], return_counts=True)
    return dict(
        share_different=float(different.mean()),
        different_pixels_by_tag={int(t): int(c) for t, c in zip(tags, counts)},
    )


def label_difference(labels_a: List[Dict[str, Any]], labels_b: List[Dict[str, Any]],
                     key: str = "track_id") -> Dict[str, Any]:
    """两帧真值的差异。目标按 key（默认 track_id）配对。

    返回
        same_objects           两边的目标集合是否相同
        paired                 配上了多少对 —— 为 0 时下面两个"最大差"没有意义
        max_center_diff_m      配对目标的 3D 框中心最大相差多少米
        max_visible_px_diff    配对目标的可见像素数最大相差多少
    """
    by_key_a = {d[key]: d for d in labels_a}
    by_key_b = {d[key]: d for d in labels_b}
    common = sorted(set(by_key_a) & set(by_key_b))
    center_diff, visible_diff = 0.0, 0
    for k in common:
        ca = np.array(by_key_a[k]["box3d"]["center"])
        cb = np.array(by_key_b[k]["box3d"]["center"])
        center_diff = max(center_diff, float(np.linalg.norm(ca - cb)))
        visible_diff = max(visible_diff, abs((by_key_a[k]["visible_px"] or 0) - (by_key_b[k]["visible_px"] or 0)))
    return dict(
        same_objects=set(by_key_a) == set(by_key_b),
        paired=len(common),
        max_center_diff_m=center_diff,
        max_visible_px_diff=int(visible_diff),
    )


def compare_sequences(a: SequenceReader, b: SequenceReader, max_frames: Optional[int] = None) -> Dict[str, Any]:
    """逐帧比较两段采集，返回汇总后的差异。"""
    n = min(len(a), len(b)) if max_frames is None else min(len(a), len(b), max_frames)
    ego_diff, center_diff, visible_diff, paired = [], [], [], 0
    same_objects = True
    same_status = True
    rgb_rows: List[Dict[str, float]] = []
    depth_share, semantic_same, track_same = [], [], []
    depth_by_tag: Counter = Counter()

    for i in range(n):
        fa, fb = a.load_frame(a.indices[i]), b.load_frame(b.indices[i])
        # ---- 状态层 -------------------------------------------------------
        # 位姿矩阵最后一列的前三个数就是位置
        ego_diff.append(float(np.linalg.norm(np.array(fa.record["ego_world"])[:3, 3]
                                             - np.array(fb.record["ego_world"])[:3, 3])))
        ld = label_difference(fa.labels, fb.labels)
        same_objects &= ld["same_objects"]
        # 场景模式下行为树状态也应逐帧相同（同一时刻结束）；随机交通 / 版本 1 的数据两边都是 None
        same_status &= fa.record.get("scenario_status") == fb.record.get("scenario_status")
        paired += ld["paired"]
        center_diff.append(ld["max_center_diff_m"])
        visible_diff.append(ld["max_visible_px_diff"])
        # ---- 图像层 -------------------------------------------------------
        rgb_rows.append(image_difference(fa.rgb, fb.rgb, threshold=2))
        dd = depth_difference(fa.depth_m, fb.depth_m, fa.semantic)
        depth_share.append(dd["share_different"])
        depth_by_tag.update(dd["different_pixels_by_tag"])
        semantic_same.append(float((fa.semantic == fb.semantic).mean()))
        track_same.append(float((a.track_id_image(fa) == b.track_id_image(fb)).mean()))

    total_depth_diff = max(1, sum(depth_by_tag.values()))
    max_ego, max_center = max(ego_diff), max(center_diff)
    return dict(
        frames_compared=n,
        frames_a=len(a), frames_b=len(b),
        state=dict(
            max_ego_position_diff_m=max_ego,
            max_object_center_diff_m=max_center,
            same_objects_every_frame=bool(same_objects),
            object_pairs_compared=int(paired),
            same_scenario_status_every_frame=bool(same_status),
            # 1e-4 m = 0.1 mm：远小于任何有意义的位置差，只用来容忍浮点数存取时的舍入。
            # 必须配上了目标才算数，否则"最大差为 0"只是因为没有东西可比。
            identical=bool(same_objects and paired > 0 and max_ego < 1e-4 and max_center < 1e-4),
        ),
        labels=dict(max_visible_px_diff=int(max(visible_diff))),
        images=dict(
            rgb={key: float(np.mean([r[key] for r in rgb_rows])) for key in rgb_rows[0]},
            depth=dict(
                share_different=float(np.mean(depth_share)),
                tolerance_m=DEPTH_TOLERANCE_M,
                # 差异像素在各语义类别上的占比，只列前 5 个
                different_pixels_by_class={TAG_NAMES.get(t, str(t)): c / total_depth_diff
                                           for t, c in depth_by_tag.most_common(5)},
            ),
            semantic=dict(share_identical=float(np.mean(semantic_same))),
            instance=dict(share_identical=float(np.mean(track_same))),
        ),
    )
