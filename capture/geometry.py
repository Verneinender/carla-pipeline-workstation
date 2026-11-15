"""坐标变换与相机投影。只用 NumPy，不依赖 CARLA，所以可以脱离仿真器做单元测试。

本文件涉及三个坐标系，先约定清楚：

1. CARLA / Unreal 坐标系（左手系）：x 朝前，y 朝右，z 朝上。
   世界坐标、actor 自身坐标、CARLA 相机坐标都是这个约定。

2. 相机光学坐标系（计算机视觉的通用约定，右手系）：x 朝右，y 朝下，z 朝前。
   它和图像像素的方向一致（u 向右增大，v 向下增大），z 就是"深度"。
   针孔投影公式是在这个坐标系里写的。

3. 右手车体坐标系（ROS、KITTI、nuScenes 的约定）：x 朝前，y 朝左，z 朝上。
   保存 3D 框时用它，方便直接对接现成的检测代码。
   与 CARLA 坐标只差 y 轴方向：y 取反，绕 z 的转角 yaw 也取反。

"变换矩阵"在这里统一指 4×4 齐次矩阵 M：把"子坐标系里的点"变成"父坐标系里的点"。
例如 actor 的世界矩阵把 actor 自身坐标系里的点变到世界坐标系。
多级变换就是矩阵连乘：世界点 = M_actor @ M_bbox @ 局部点。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

BBox2D = Tuple[float, float, float, float]  # (x1, y1, x2, y2)，左上角与右下角

# CARLA 相机坐标 (x 前, y 右, z 上)  →  光学坐标 (x 右, y 下, z 前)
#   x_cv =  y_ue
#   y_cv = -z_ue
#   z_cv =  x_ue
UE_CAM_TO_CV = np.array(
    [[0.0, 1.0, 0.0],
     [0.0, 0.0, -1.0],
     [1.0, 0.0, 0.0]]
)

# 长方体 8 个角点的符号组合：先下面 4 个，再上面 4 个
_CORNER_SIGNS = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
    dtype=float,
)
# 12 条棱，用角点下标表示：底面 4 条、顶面 4 条、竖直 4 条
BOX_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


# --------------------------------------------------------------------------
# 相机内参
# --------------------------------------------------------------------------
def intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """由图像尺寸和水平视场角得到内参矩阵 K。

    针孔模型里，焦距 f（单位：像素）满足 tan(fov/2) = (width/2) / f。
    CARLA 的像素是正方形的，所以 fx = fy = f；主点在图像中心。

        K = | f  0  cx |
            | 0  f  cy |
            | 0  0   1 |
    """
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, width / 2.0],
                     [0.0, f, height / 2.0],
                     [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------
# 刚体变换
# --------------------------------------------------------------------------
def transform_matrix(location: Sequence[float], rotation_rpy_deg: Sequence[float]) -> np.ndarray:
    """由位置 (x, y, z) 和欧拉角 (roll, pitch, yaw)（单位：度）得到 4×4 变换矩阵。

    与 CARLA 的 carla.Transform.get_matrix() 完全一致（单元测试里逐元素比对过）。
    自己实现一遍有两个好处：不依赖 CARLA 就能做几何计算；也能看清矩阵里每一项的来历。
    """
    x, y, z = location
    roll, pitch, yaw = (math.radians(a) for a in rotation_rpy_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
        [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
        [sp,      -cp * sr,               cp * cr,                 z],
        [0.0,     0.0,                    0.0,                     1.0],
    ])


def invert_rigid(m: np.ndarray) -> np.ndarray:
    """刚体变换的逆。

    刚体变换 = 旋转 R + 平移 t。旋转矩阵的逆就是它的转置，所以不必做通用的矩阵求逆：
        M⁻¹ = | Rᵀ  -Rᵀt |
              | 0     1  |
    比 np.linalg.inv 更快，也没有数值误差累积。
    """
    r = m[:3, :3]
    t = m[:3, 3]
    out = np.eye(4)
    out[:3, :3] = r.T
    out[:3, 3] = -r.T @ t
    return out


def apply_transform(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """把 4×4 变换作用到 N×3 的点上，返回 N×3。"""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points @ m[:3, :3].T + m[:3, 3]


def yaw_from_matrix(m: np.ndarray) -> float:
    """从变换矩阵里取出绕 z 轴的转角（弧度）。

    矩阵第一列是"局部 x 轴在父坐标系里的方向"，它在水平面上的方位角就是 yaw。
    """
    return math.atan2(m[1, 0], m[0, 0])


# --------------------------------------------------------------------------
# 包围盒
# --------------------------------------------------------------------------
def box_corners(extent: Sequence[float]) -> np.ndarray:
    """以原点为中心的长方体的 8 个角点（8×3）。

    extent 是 CARLA 的约定：半长、半宽、半高，所以整车长度是 2 * extent[0]。
    """
    return _CORNER_SIGNS * np.asarray(extent, dtype=float)


# --------------------------------------------------------------------------
# 投影
# --------------------------------------------------------------------------
def world_to_camera_cv(points_world: np.ndarray, camera_world_matrix: np.ndarray) -> np.ndarray:
    """世界坐标 → 相机光学坐标。

    分两步：
      1. 用相机世界矩阵的逆，把点变到 CARLA 的相机坐标系；
      2. 换轴，变到光学坐标系（x 右，y 下，z 前）。
    """
    p_ue = apply_transform(invert_rigid(camera_world_matrix), points_world)
    return p_ue @ UE_CAM_TO_CV.T


def project(k: np.ndarray, points_cv: np.ndarray) -> np.ndarray:
    """针孔投影：光学坐标系里的 3D 点 → 像素坐标 (u, v)。

        u = fx * x / z + cx
        v = fy * y / z + cy

    "除以 z"就是透视：同样大小的物体，越远（z 越大）在图像上越小。
    调用前必须保证 z > 0（点在相机前方），否则结果没有意义。
    """
    points_cv = np.asarray(points_cv, dtype=float).reshape(-1, 3)
    uvw = points_cv @ k.T
    return uvw[:, :2] / uvw[:, 2:3]


def clip_segment_to_near(p: np.ndarray, q: np.ndarray, near: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """把线段 pq 裁剪到相机前方（z >= near）的部分；整段都在后方则返回 None。

    为什么需要：一辆车从自车旁边经过时，包围盒的一部分在相机后方。
    后方的点如果照样套投影公式，z 为负，会被"翻"到图像的另一侧，得到完全错误的框。
    正确做法是先在 3D 里把棱裁到近平面，再投影。
    """
    zp, zq = p[2], q[2]
    if zp < near and zq < near:
        return None
    if zp >= near and zq >= near:
        return p, q
    # 一端在前一端在后：求线段与平面 z = near 的交点
    t = (near - zp) / (zq - zp)
    cut = p + t * (q - p)
    return (cut, q) if zp < near else (p, cut)


def box_edges_image(corners_cv: np.ndarray, k: np.ndarray, near: float = 0.1) -> List[Tuple[np.ndarray, np.ndarray]]:
    """长方体 12 条棱在图像上的线段（已做近平面裁剪）。用于画 3D 线框，也用于求 2D 框。"""
    segments = []
    for i, j in BOX_EDGES:
        clipped = clip_segment_to_near(corners_cv[i], corners_cv[j], near)
        if clipped is None:
            continue
        uv = project(k, np.stack(clipped))
        segments.append((uv[0], uv[1]))
    return segments


def amodal_bbox(corners_cv: np.ndarray, k: np.ndarray, near: float = 0.1) -> Optional[BBox2D]:
    """3D 包围盒投影后的外接矩形，即"完整框"（amodal box）。

    完整框描述的是物体的全部范围，不管它有没有被遮挡、有没有超出图像边界。
    与之相对的是"可见框"：只包住实际看得见的像素。两者的差别正是遮挡和截断的信息。
    物体完全在相机后方时返回 None。
    """
    segments = box_edges_image(corners_cv, k, near)
    if not segments:
        return None
    pts = np.array([p for seg in segments for p in seg])
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def clip_bbox(bbox: BBox2D, width: int, height: int) -> Optional[BBox2D]:
    """把 2D 框裁到图像范围内；与图像没有交集则返回 None。"""
    x1, y1, x2, y2 = bbox
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(width), x2), min(float(height), y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return cx1, cy1, cx2, cy2


def bbox_area(bbox: BBox2D) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def truncation(bbox: BBox2D, width: int, height: int) -> float:
    """截断率：完整框有多大比例落在图像之外。0 表示完全在图内，1 表示完全在图外。"""
    area = bbox_area(bbox)
    if area <= 0.0:
        return 1.0
    clipped = clip_bbox(bbox, width, height)
    return 1.0 if clipped is None else 1.0 - bbox_area(clipped) / area


# --------------------------------------------------------------------------
# CARLA 左手系 → 右手车体系
# --------------------------------------------------------------------------
def ue_to_rh_points(points: np.ndarray) -> np.ndarray:
    """CARLA 坐标 (x 前, y 右, z 上) → 右手系 (x 前, y 左, z 上)：只需把 y 取反。"""
    out = np.array(points, dtype=float, copy=True).reshape(-1, 3)
    out[:, 1] *= -1.0
    return out


def ue_to_rh_yaw(yaw: float) -> float:
    """y 轴翻转后，绕 z 的转角方向也随之翻转；结果归一化到 [-π, π]（两端表示同一个方向）。"""
    yaw = -yaw
    return math.atan2(math.sin(yaw), math.cos(yaw))
