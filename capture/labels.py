"""由仿真器里的 actor 状态生成 2D / 3D 真值。

核心思路：仿真器知道每个交通参与者的精确位姿和尺寸，所以真值应该直接从这些状态
计算出来，而不是从传感器数据（点云、分割图）里反推。传感器数据只用来回答一个
仿真器状态回答不了的问题——"这个目标在这一帧里实际看得见多少"。

    3D 框   ← actor 的位姿 + 包围盒尺寸（精确，与遮挡无关）
    完整 2D 框 ← 3D 框的 8 个角点投影到图像（精确，与遮挡无关）
    可见像素数、可见 2D 框 ← 实例分割图里属于该 actor 的像素（反映遮挡）
    LiDAR 点数 ← 语义 LiDAR 里打在该 actor 上的点（反映 LiDAR 能否看到它）

build_labels() 是纯函数：输入是普通的 NumPy 数组和 ActorState，不接触 CARLA，
因此可以用合成数据做单元测试。与 CARLA 打交道的部分集中在 collect_actor_states()。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

from . import geometry as geo
from .classes import CATEGORY_ID, DYNAMIC_TAGS, category_from_tags


@dataclass
class ActorState:
    """某一帧里一个交通参与者的状态（已经脱离 CARLA 对象，只剩数值）。"""
    actor_id: int
    type_id: str                 # 蓝图名，例如 vehicle.audi.tt
    category: str                # 统一类别，见 classes.py
    world_matrix: np.ndarray     # 4×4：actor 坐标 → 世界坐标
    bbox_matrix: np.ndarray      # 4×4：包围盒中心坐标 → actor 坐标（包围盒中心通常不在 actor 原点）
    extent: np.ndarray           # 半长、半宽、半高（米）
    velocity: np.ndarray         # 世界坐标系下的速度（米/秒）


# 行人骨骼点只是关节中心，身体还有厚度；在水平方向上给骨骼范围加这么多余量（米）
PEDESTRIAN_FLESH_MARGIN_M = 0.10


def pedestrian_box_from_points(
    bone_points_local: np.ndarray,
    base_center: np.ndarray,
    base_extent: np.ndarray,
    margin: float = PEDESTRIAN_FLESH_MARGIN_M,
):
    """由行人骨骼关节的位置（行人自身坐标系，N×3）算出贴合当前姿态的包围盒。

    为什么需要：CARLA 给行人的包围盒是固定的碰撞"胶囊"（约 0.38 m 宽），不随姿态变化。
    实测行人迈步、摆臂时骨骼横向可达 ±0.44 m，手脚会伸出这个盒子。
    对检测任务来说，行人的真值框应该包住整个人，所以这里按每帧的骨骼位置重新算。

    水平方向（x、y）取骨骼范围加余量，且不小于原包围盒；
    竖直方向（z）沿用原包围盒——实测它上下贴合得很好。
    返回 (中心, 半尺寸)，都在行人自身坐标系里。
    """
    lo = np.minimum(bone_points_local[:, :2].min(axis=0) - margin, base_center[:2] - base_extent[:2])
    hi = np.maximum(bone_points_local[:, :2].max(axis=0) + margin, base_center[:2] + base_extent[:2])
    center = np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, base_center[2]])
    extent = np.array([(hi[0] - lo[0]) / 2.0, (hi[1] - lo[1]) / 2.0, base_extent[2]])
    return center, extent


def apply_motion_velocity(states: List[ActorState], previous_positions: Dict[int, np.ndarray], dt: float) -> Dict[int, np.ndarray]:
    """用相邻两帧的位移计算速度，写回 states，并返回本帧的位置供下一帧使用。

    为什么不直接用 CARLA 报告的速度：实测 AI 控制的行人速度恒为 0（尽管人在走）。
    位移除以时间步长对所有 actor 都成立，而且在固定步长的同步模式下是精确的。
    """
    positions: Dict[int, np.ndarray] = {}
    for s in states:
        position = s.world_matrix[:3, 3].copy()
        positions[s.actor_id] = position
        if s.actor_id in previous_positions:
            s.velocity = (position - previous_positions[s.actor_id]) / dt
    return positions


# --------------------------------------------------------------------------
# 与 CARLA 打交道的部分
# --------------------------------------------------------------------------
def collect_actor_states(
    world,
    snapshot,
    exclude_ids: Iterable[int] = (),
    around: Optional[np.ndarray] = None,
    radius_m: Optional[float] = None,
    pedestrian_pose_boxes: bool = True,
) -> List[ActorState]:
    """读取当前世界里车辆和行人的状态。

    位姿从 snapshot（world.tick() 之后的世界快照）里取，而不是 actor.get_transform()：
    快照保证所有 actor 的位姿来自同一个仿真帧，与同一帧的传感器数据对应。

    around / radius_m：只读取这个世界坐标点周围一定半径内的 actor。
    读取行人骨骼需要对每个行人单独向服务器发一次请求，限定范围可以省掉远处行人的开销。
    """
    exclude = set(exclude_ids)
    states: List[ActorState] = []
    actors = world.get_actors()
    for actor in list(actors.filter("vehicle.*")) + list(actors.filter("walker.pedestrian.*")):
        if actor.id in exclude:
            continue
        snap = snapshot.find(actor.id)
        if snap is None:  # 这一帧刚生成或刚销毁
            continue
        category = category_from_tags(actor.semantic_tags, actor.type_id)
        if category is None:
            continue
        world_matrix = np.array(snap.get_transform().get_matrix())
        if around is not None and radius_m is not None:
            if np.linalg.norm(world_matrix[:2, 3] - np.asarray(around)[:2]) > radius_m:
                continue
        bb = actor.bounding_box
        center = np.array([bb.location.x, bb.location.y, bb.location.z])
        extent = np.array([bb.extent.x, bb.extent.y, bb.extent.z])
        rotation = (bb.rotation.roll, bb.rotation.pitch, bb.rotation.yaw)
        if category == "pedestrian" and pedestrian_pose_boxes:
            bones = actor.get_bones().bone_transforms
            if bones:
                points_world = np.array([[b.world.location.x, b.world.location.y, b.world.location.z] for b in bones])
                points_local = geo.apply_transform(geo.invert_rigid(world_matrix), points_world)
                center, extent = pedestrian_box_from_points(points_local, center, extent)
                rotation = (0.0, 0.0, 0.0)
        vel = snap.get_velocity()
        states.append(ActorState(
            actor_id=actor.id,
            type_id=actor.type_id,
            category=category,
            world_matrix=world_matrix,
            bbox_matrix=geo.transform_matrix(center, rotation),
            extent=extent,
            velocity=np.array([vel.x, vel.y, vel.z]),
        ))
    return states


# --------------------------------------------------------------------------
# 纯计算部分
# --------------------------------------------------------------------------
def build_labels(
    states: List[ActorState],
    ego_world_matrix: np.ndarray,
    camera_world_matrix: np.ndarray,
    k: np.ndarray,
    width: int,
    height: int,
    tag_img: Optional[np.ndarray] = None,
    id_img: Optional[np.ndarray] = None,
    lidar_obj_idx: Optional[np.ndarray] = None,
    max_distance_m: float = 100.0,
) -> List[Dict]:
    """为一帧生成全部真值。

    参数
        states               本帧所有交通参与者的状态（不含自车）
        ego_world_matrix     自车 → 世界
        camera_world_matrix  相机 → 世界
        k, width, height     相机内参与图像尺寸
        tag_img, id_img      实例分割图解码出的语义标签图与 actor 编号图（见 decode.py）
        lidar_obj_idx        语义 LiDAR 每个点打到的 actor 编号（一维数组）
        max_distance_m       只保留离自车这个距离以内的目标

    返回的每个字典：
        id, category, category_id, type_id
        box3d            自车右手系下的 3D 框：center [x, y, z]、size [长, 宽, 高]、yaw（弧度）
        distance         包围盒中心到自车原点的水平距离（米）
        speed            速度大小（米/秒）
        bbox_amodal      完整 2D 框 [x1, y1, x2, y2]，可能超出图像；不在相机前方时为 None
        bbox_clipped     完整框裁到图像内的部分；与图像无交集时为 None
        truncation       完整框落在图像外的比例
        visible_px       属于该目标的可见像素数（需要 tag_img 和 id_img）
        bbox_visible     紧贴可见像素的 2D 框；没有可见像素时为 None
        box_fill         可见像素数 / 裁剪后完整框的面积
        lidar_points     打在该目标上的 LiDAR 点数（需要 lidar_obj_idx）
    """
    world_to_ego = geo.invert_rigid(ego_world_matrix)
    have_masks = tag_img is not None and id_img is not None
    dynamic_mask = np.isin(tag_img, DYNAMIC_TAGS) if have_masks else None
    lidar_counts = None
    if lidar_obj_idx is not None:
        ids, counts = np.unique(lidar_obj_idx, return_counts=True)
        lidar_counts = dict(zip(ids.tolist(), counts.tolist()))

    labels: List[Dict] = []
    for s in states:
        # ---- 3D 框 --------------------------------------------------------
        # 变换链：包围盒中心坐标 → actor 坐标 → 世界坐标 → 自车坐标
        box_to_world = s.world_matrix @ s.bbox_matrix
        box_to_ego = world_to_ego @ box_to_world
        center_ue = box_to_ego[:3, 3]
        distance = float(math.hypot(center_ue[0], center_ue[1]))
        if distance > max_distance_m:
            continue
        center_rh = geo.ue_to_rh_points(center_ue)[0]
        yaw_rh = geo.ue_to_rh_yaw(geo.yaw_from_matrix(box_to_ego))

        label: Dict = dict(
            id=int(s.actor_id),
            category=s.category,
            category_id=CATEGORY_ID[s.category],
            type_id=s.type_id,
            box3d=dict(
                center=[float(v) for v in center_rh],
                size=[float(2.0 * e) for e in s.extent],  # extent 是半尺寸
                yaw=float(yaw_rh),
            ),
            distance=distance,
            speed=float(np.linalg.norm(s.velocity)),
            bbox_amodal=None, bbox_clipped=None, truncation=1.0,
            visible_px=None, bbox_visible=None, box_fill=None,
            lidar_points=None,
        )

        # ---- 完整 2D 框：8 个角点 → 世界 → 相机 → 像素 ----------------------
        corners_world = geo.apply_transform(box_to_world, geo.box_corners(s.extent))
        corners_cv = geo.world_to_camera_cv(corners_world, camera_world_matrix)
        amodal = geo.amodal_bbox(corners_cv, k)
        if amodal is not None:
            label["bbox_amodal"] = [float(v) for v in amodal]
            label["truncation"] = float(geo.truncation(amodal, width, height))
            clipped = geo.clip_bbox(amodal, width, height)
            if clipped is not None:
                label["bbox_clipped"] = [float(v) for v in clipped]

        # ---- 可见性：实例分割图里属于这个 actor 的像素 ----------------------
        if have_masks:
            # 图像里的编号只有 16 位，所以比较前先取 actor.id 的低 16 位
            mask = (id_img == (s.actor_id & 0xFFFF)) & dynamic_mask
            visible_px = int(mask.sum())
            label["visible_px"] = visible_px
            if visible_px > 0:
                vs, us = np.nonzero(mask)
                # +1 是因为像素有宽度：占据第 u 列的像素，右边界在 u + 1
                label["bbox_visible"] = [float(us.min()), float(vs.min()),
                                         float(us.max() + 1), float(vs.max() + 1)]
            if label["bbox_clipped"] is not None:
                label["box_fill"] = float(visible_px / max(1.0, geo.bbox_area(tuple(label["bbox_clipped"]))))

        # ---- LiDAR 点数 ---------------------------------------------------
        if lidar_counts is not None:
            label["lidar_points"] = int(lidar_counts.get(s.actor_id, 0))

        labels.append(label)

    labels.sort(key=lambda d: d["distance"])
    return labels


def label_completeness(
    labels: List[Dict],
    tag_img: np.ndarray,
    id_img: np.ndarray,
    ego_id: int,
    known_actor_ids: Optional[Iterable[int]] = None,
) -> Dict[str, int]:
    """检查标注是否完整：图像里所有"交通参与者"像素，是不是都能对应到某个有标注的目标。

    返回像素计数：
        labeled    属于有标注目标的像素
        ego        属于自车的像素（相机能看到自己的车头时）
        unlabeled  语义上是车或人，却不属于任何有标注目标的像素

    如果传入 known_actor_ids（场景里全部车辆和行人的 id），还会把 unlabeled 再拆成两类：
        unlabeled_out_of_range  属于某个已知 actor，只是它超出了标注距离上限 —— 这是过滤设置，不是错误
        unlabeled_non_actor     不属于任何已知 actor —— 这才是真正的漏标（例如地图自带的停放车辆）
    """
    dynamic = np.isin(tag_img, DYNAMIC_TAGS)
    ids = id_img[dynamic]
    labeled_ids = np.array([d["id"] & 0xFFFF for d in labels], dtype=np.int32)
    is_labeled = np.isin(ids, labeled_ids)
    is_ego = ids == (ego_id & 0xFFFF)
    unlabeled = ~is_labeled & ~is_ego
    result = dict(
        labeled=int(is_labeled.sum()),
        ego=int((is_ego & ~is_labeled).sum()),
        unlabeled=int(unlabeled.sum()),
    )
    if known_actor_ids is not None:
        known = np.array([i & 0xFFFF for i in known_actor_ids], dtype=np.int32)
        out_of_range = unlabeled & np.isin(ids, known)
        result["unlabeled_out_of_range"] = int(out_of_range.sum())
        result["unlabeled_non_actor"] = int((unlabeled & ~out_of_range).sum())
    return result
