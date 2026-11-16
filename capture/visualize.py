"""可视化：把真值和各种模态画成人能看的图。只用于检查和展示，不参与数据生成。"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from . import geometry as geo
from .classes import DYNAMIC_TAGS

# 每个类别一种颜色（OpenCV 的颜色顺序是 B, G, R）
CATEGORY_COLORS = {
    "car": (0, 200, 0), "truck": (0, 140, 255), "bus": (0, 80, 255),
    "motorcycle": (255, 0, 255), "bicycle": (255, 200, 0), "pedestrian": (0, 0, 255),
}


def draw_labels(bgr: np.ndarray, labels: List[Dict], camera_world: np.ndarray, ego_world: np.ndarray,
                k: np.ndarray) -> np.ndarray:
    """在图像上画 3D 线框（彩色）和可见 2D 框（白色）。只画至少有一个可见像素的目标。

    线框不是直接用采集时算好的角点，而是从保存下来的 box3d（右手自车系）重新算回去：
        右手自车系 → CARLA 自车系（y、yaw 取反回去）→ 世界 → 相机 → 像素
    这样画出来的线框如果和图像对得上，就同时验证了"保存的数据"和"坐标约定的说明"是自洽的。
    """
    img = np.ascontiguousarray(bgr[..., :3]).copy()
    for d in labels:
        if d["bbox_clipped"] is None or not d["visible_px"]:
            continue
        color = CATEGORY_COLORS[d["category"]]
        box = d["box3d"]
        cx, cy, cz = box["center"]
        box_to_ego = geo.transform_matrix((cx, -cy, cz), (0.0, 0.0, -np.degrees(box["yaw"])))
        corners_world = geo.apply_transform(ego_world @ box_to_ego, geo.box_corners(np.array(box["size"]) / 2.0))
        corners_cv = geo.world_to_camera_cv(corners_world, camera_world)
        for p, q in geo.box_edges_image(corners_cv, k):
            cv2.line(img, (int(round(p[0])), int(round(p[1]))), (int(round(q[0])), int(round(q[1]))),
                     color, 1, cv2.LINE_AA)
        if d["bbox_visible"] is not None:
            x1, y1, x2, y2 = (int(v) for v in d["bbox_visible"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
            # 场景模式下标出实体名（例如 walker / lead），方便核对"标注对上了哪个场景实体"
            role = f' [{d["role"]}]' if d.get("role") else ""
            cv2.putText(img, f'{d["category"]}{role} {d["distance"]:.0f}m', (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img


def colorize_depth(depth_m: np.ndarray, max_m: float = 100.0) -> np.ndarray:
    """深度图 → 伪彩色图。

    用对数刻度：近处 1 米的变化和远处 10 米的变化在画面上同样明显。
    如果用线性刻度，前 20 米会挤在很窄的一段颜色里，看不出细节。
    """
    clipped = np.clip(depth_m, 0.5, max_m)
    normalized = (np.log(clipped) - np.log(0.5)) / (np.log(max_m) - np.log(0.5))
    return cv2.applyColorMap((255 * (1.0 - normalized)).astype(np.uint8), cv2.COLORMAP_TURBO)  # 近处暖色


def colorize_instances(semantic: np.ndarray, actor_id: np.ndarray) -> np.ndarray:
    """实例分割 → 彩色图：交通参与者每个实例一种颜色，背景按语义标签显示成灰度。"""
    out = np.repeat((semantic.astype(np.uint16) * 8 % 200)[..., None], 3, axis=2).astype(np.uint8)
    dynamic = np.isin(semantic, DYNAMIC_TAGS)
    ids = actor_id[dynamic].astype(np.int64)
    # 用三个互不相关的乘数把编号散列成颜色，相邻编号的颜色差别也足够大；+60 保证不会太暗
    out[dynamic] = np.stack([(ids * 37) % 196 + 60, (ids * 91) % 196 + 60, (ids * 157) % 196 + 60], axis=1)
    return out
