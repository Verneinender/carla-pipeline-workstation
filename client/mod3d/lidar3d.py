# app/mod3d/lidar3d.py
# -*- coding: utf-8 -*-
from typing import Dict, List, Tuple
import numpy as np

# —— 与 detect2d.py 对齐：
# VEHICLE_TAGS = {13,14,15,16,18,19}
# CLASS_MAP = {13:2,14:0,15:0,16:0,18:1,19:2}  # 0=vehicle,1=bicycle,2=motorcycle
VEHICLE_TAGS = {13, 14, 15, 16, 18, 19}
CLASS_MAP = {13: 2, 14: 0, 15: 0, 16: 0, 18: 1, 19: 2}

# —— 单车的“常识尺寸”约束（米）——
_SINGLE_MAX_WIDTH  = 3.2
_SINGLE_MAX_LENGTH = 7.5

# —— 缺口分割阈值（轴上投影的最小分割间隔，米）——
_AXIS_GAP_THR      = 1.1
_CLUSTER_EPS       = 0.6  # 网格并查集近邻步长

def filter_fov_and_range(xyz: np.ndarray, max_range_m: float) -> np.ndarray:
    """按水平距离过滤到最大半径。"""
    r = np.linalg.norm(xyz[:, :2], axis=1)
    return r <= max_range_m

def pca_main_axis(points_xy: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    对 (x,y) 做 PCA，返回 (yaw, unit_vec_u)
    yaw: 主方向的朝向角（rad）
    unit_vec_u: 长度为 1 的主方向向量 [ux, uy]
    """
    if points_xy.shape[0] < 5:
        return 0.0, np.array([1.0, 0.0], dtype=np.float32)
    pts = points_xy - points_xy.mean(axis=0, keepdims=True)
    cov = np.cov(pts.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    main = eigvecs[:, np.argmax(eigvals)]  # 2x1
    yaw = float(np.arctan2(main[1], main[0]))
    u = main.astype(np.float32)
    n = np.linalg.norm(u) + 1e-9
    u = u / n
    return yaw, u

def oriented_bbox_xy(points_xy: np.ndarray) -> Tuple[float,float,float,float,float]:
    """
    返回 (cx, cy, yaw, length, width) —— 基于 PCA 的有向包围盒近似
    """
    yaw, _ = pca_main_axis(points_xy)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s],[s, c]], dtype=np.float32)
    rot = (R.T @ (points_xy.T)).T  # 旋转到主轴系
    x_min, y_min = rot[:,0].min(), rot[:,1].min()
    x_max, y_max = rot[:,0].max(), rot[:,1].max()
    l, w = float(x_max - x_min), float(y_max - y_min)
    # 还原中心
    cx_rot, cy_rot = (x_min + x_max)/2.0, (y_min + y_max)/2.0
    center = R @ np.array([cx_rot, cy_rot], dtype=np.float32)
    cx, cy = float(center[0]), float(center[1])
    return cx, cy, yaw, max(l, 0.01), max(w, 0.01)

# ---------- 轻量网格并查集聚类（用于 inst<=0 的车辆点） ----------
class _UF:
    def __init__(self):
        self.p = {}
        self.sz = {}
    def find(self, a):
        if self.p.get(a, a) != a:
            self.p[a] = self.find(self.p[a])
        else:
            self.p[a] = a
        return self.p[a]
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        sa, sb = self.sz.get(ra,1), self.sz.get(rb,1)
        if sa < sb: ra, rb = rb, ra
        self.p[rb] = ra
        self.sz[ra] = sa + sb

def _cluster_semantic_veh(points_xy: np.ndarray, eps: float = _CLUSTER_EPS) -> List[np.ndarray]:
    """
    对没有实例 ID 的车辆语义点做网格并查集聚类。
    eps: 近似邻接步长（米）
    返回：每簇的索引数组列表
    """
    if points_xy.shape[0] == 0:
        return []
    gx = np.floor(points_xy[:,0] / eps).astype(np.int32)
    gy = np.floor(points_xy[:,1] / eps).astype(np.int32)
    cells = np.stack([gx, gy], axis=1)
    cell_to_idx = {}
    for i, (cx, cy) in enumerate(cells):
        cell_to_idx.setdefault((int(cx), int(cy)), []).append(i)
    uf = _UF()
    keys = list(cell_to_idx.keys())
    for (cx, cy) in keys:
        uf.p.setdefault((cx,cy), (cx,cy))
        uf.sz.setdefault((cx,cy), 1)
    nbrs = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
    for (cx, cy) in keys:
        for dx, dy in nbrs:
            nb = (cx+dx, cy+dy)
            if nb in cell_to_idx:
                uf.union((cx,cy), nb)
    root_to_cells = {}
    for k in keys:
        r = uf.find(k)
        root_to_cells.setdefault(r, []).append(k)
    clusters = []
    for r, cells_list in root_to_cells.items():
        idx = []
        for c in cells_list:
            idx.extend(cell_to_idx[c])
        clusters.append(np.array(idx, dtype=np.int32))
    return clusters

# ---------- 基于主轴缺口的递归分割 ----------
def _split_by_axis_gap(points_xy: np.ndarray,
                       idx_in: np.ndarray,
                       min_points: int,
                       gap_thr: float = _AXIS_GAP_THR,
                       max_depth: int = 3) -> List[np.ndarray]:
    """
    沿 PCA 主轴寻找最大的“投影间隙”，若 gap > gap_thr 且两侧点数≥min_points，则一分为二并递归。
    返回：若干子簇（相对于原 points_xy 的索引）
    """
    if idx_in.size < 2*min_points or max_depth <= 0:
        return [idx_in]

    P = points_xy[idx_in]
    _, u = pca_main_axis(P)
    t = P @ u  # 投影
    order = np.argsort(t)
    t_sorted = t[order]
    idx_sorted = idx_in[order]

    gaps = np.diff(t_sorted)
    if gaps.size == 0:
        return [idx_in]

    best_pos = -1
    best_gap = -1.0
    for i, g in enumerate(gaps):
        left_n = i + 1
        right_n = gaps.size - i
        if g > best_gap and (left_n >= min_points) and (right_n >= min_points):
            best_gap = g
            best_pos = i

    if best_gap >= gap_thr and best_pos >= 0:
        left_idx  = idx_sorted[:best_pos+1]
        right_idx = idx_sorted[best_pos+1:]
        out = []
        out.extend(_split_by_axis_gap(points_xy, left_idx,  min_points, gap_thr, max_depth-1))
        out.extend(_split_by_axis_gap(points_xy, right_idx, min_points, gap_thr, max_depth-1))
        return out
    else:
        return [idx_in]

def _maybe_split_by_size(points_xy: np.ndarray,
                         idx_in: np.ndarray,
                         min_points: int,
                         max_width: float = _SINGLE_MAX_WIDTH,
                         max_length: float = _SINGLE_MAX_LENGTH,
                         gap_thr: float = _AXIS_GAP_THR) -> List[np.ndarray]:
    """
    若一个簇的有向框尺寸超过单车阈值（宽或长过大），尝试进行一次主轴 gap 分割。
    """
    P = points_xy[idx_in]
    _, _, _, L, W = oriented_bbox_xy(P)
    if (L > max_length) or (W > max_width):
        return _split_by_axis_gap(points_xy, idx_in, min_points, gap_thr, max_depth=2)
    return [idx_in]

def _make_box_dict(inst_id: int, tag: int, P: np.ndarray, S: np.ndarray) -> Dict:
    """从点簇构造 box 字典，包含 tag / cls / num_points 等信息。"""
    z_min, z_max = P[:,2].min(), P[:,2].max()
    h = float(max(0.05, z_max - z_min))
    cx, cy, yaw, length, width = oriented_bbox_xy(P[:, :2])
    cz = float(np.median(P[:,2]))
    # 主语义：用簇内出现频次最高者
    tag_c = int(np.bincount(S).argmax()) if S.size else int(tag)
    cls_c = int(CLASS_MAP.get(tag_c, 0))  # 默认落到 0=vehicle
    return dict(
        inst_id=int(inst_id),
        tag=tag_c,
        cls=cls_c,
        center=[float(cx), float(cy), cz],
        yaw=float(yaw),
        size=[float(length), float(width), h],
        num_points=int(P.shape[0])
    )

def build_3d_boxes(xyz: np.ndarray, sem: np.ndarray, inst: np.ndarray,
                   max_range_m: float, min_points: int = 20) -> List[Dict]:
    """
    输出列表：每个元素为{
      "inst_id": int, "tag": int, "cls": int, "center": [x,y,z],
      "yaw": float(rad), "size": [l,w,h], "num_points": int
    }
    说明：
    - 先按范围过滤；
    - 仅保留车辆语义集合 VEHICLE_TAGS；
    - 对于 inst>0：按实例 ID 聚合；
      对于 inst<=0：粗聚类 + 主轴缺口递归分割 + 尺度约束分割。
    """
    if xyz is None or xyz.size == 0:
        return []
    keep = filter_fov_and_range(xyz, max_range_m)
    xyz = xyz[keep]; sem = sem[keep]; inst = inst[keep]
    out=[]
    if xyz.size == 0: return out

    valid = np.isin(sem, list(VEHICLE_TAGS))
    xyz = xyz[valid]; sem = sem[valid]; inst = inst[valid]
    if xyz.size == 0: return out

    # ---------- A) inst > 0：按实例 ID 聚合 ----------
    uniq_pos = np.unique(inst[inst > 0])
    for uid in uniq_pos.tolist():
        sel = (inst == uid)
        P = xyz[sel]
        if P.shape[0] < min_points:
            continue
        out.append(_make_box_dict(inst_id=int(uid), tag=int(np.bincount(sem[sel]).argmax()), P=P, S=sem[sel]))

    # ---------- B) inst <= 0：粗聚类 + 轴向缺口分割 + 尺度约束分割 ----------
    sel_unknown = (inst <= 0)
    if np.any(sel_unknown):
        P_all = xyz[sel_unknown]
        S_all = sem[sel_unknown]
        if P_all.shape[0] >= min_points:
            clusters = _cluster_semantic_veh(P_all[:, :2], eps=_CLUSTER_EPS)
            cid_seed = -1
            for idx_local in clusters:
                if idx_local.size < min_points:
                    continue
                parts = _split_by_axis_gap(P_all[:, :2], idx_local, min_points, gap_thr=_AXIS_GAP_THR, max_depth=3)
                # 尺度约束再分
                final_parts = []
                for part in parts:
                    final_parts.extend(_maybe_split_by_size(P_all[:, :2], part, min_points,
                                                           max_width=_SINGLE_MAX_WIDTH,
                                                           max_length=_SINGLE_MAX_LENGTH,
                                                           gap_thr=_AXIS_GAP_THR))
                for part in final_parts:
                    if part.size < min_points:
                        continue
                    Pc = P_all[part]
                    Sc = S_all[part]
                    out.append(_make_box_dict(inst_id=int(cid_seed), tag=int(np.bincount(Sc).argmax()), P=Pc, S=Sc))
                    cid_seed -= 1  # 负值递减，保证唯一
    return out

