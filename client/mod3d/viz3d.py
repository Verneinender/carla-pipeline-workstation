# -*- coding: utf-8 -*-
import numpy as np
import cv2
from typing import List, Dict

def make_bev_canvas(cfg):
    H = max(1, int((cfg.bev_x_max - cfg.bev_x_min) / cfg.bev_res_m_per_px))
    W = max(1, int((cfg.bev_y_max - cfg.bev_y_min) / cfg.bev_res_m_per_px))
    return np.zeros((H, W, 3), np.uint8)

def _xy_to_px(cfg, x, y):
    r = int((x - cfg.bev_x_min) / cfg.bev_res_m_per_px)
    c = int((y - cfg.bev_y_min) / cfg.bev_res_m_per_px)
    return r, c

def draw_bev(cfg, xyz: np.ndarray, boxes: List[Dict]):
    bev = make_bev_canvas(cfg)

    # --- 绘制点云（圆点） ---
    if xyz is not None and xyz.size > 0:
        z = xyz[:, 2]
        z_min = float(np.clip(z.min(), -2.0, 0.0)) if z.size else -2.0
        z_max = float(np.clip(z.max(),  2.0, 4.0)) if z.size else  2.0
        denom = max(0.01, (z_max - z_min))
        z_norm = np.clip((z - z_min) / denom, 0.0, 1.0)
        cols = (z_norm * 255.0).astype(np.uint8)

        H, W = bev.shape[:2]
        rad = max(1, int(getattr(cfg, "bev_point_radius_px", 2)))
        for i in range(xyz.shape[0]):
            r, c = _xy_to_px(cfg, float(xyz[i, 0]), float(xyz[i, 1]))
            if 0 <= r < H and 0 <= c < W:
                v = int(cols[i])
                cv2.circle(bev, (c, r), rad, (v, v, v), thickness=-1, lineType=cv2.LINE_AA)

    # --- 绘制 3D 框投影 ---
    for b in boxes or []:
        cx, cy = float(b["center"][0]), float(b["center"][1])
        l,  w  = float(b["size"][0]),   float(b["size"][1])
        yaw    = float(b["yaw"])
        dx, dy = l / 2.0, w / 2.0
        corners = np.array([[ dx,  dy],[ dx,-dy],[-dx,-dy],[-dx, dy]], dtype=np.float32)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float32)
        world = (R @ corners.T).T + np.array([cx, cy], dtype=np.float32)
        pts = []
        for p in world:
            r, c_ = _xy_to_px(cfg, float(p[0]), float(p[1]))
            pts.append([c_, r])
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(bev, [pts], isClosed=True, color=(0,255,0), thickness=2)
        # 朝向箭头
        r2, c2 = _xy_to_px(cfg, float(cx + 0.5*np.cos(yaw)), float(cy + 0.5*np.sin(yaw)))
        r1, c1 = _xy_to_px(cfg, float(cx), float(cy))
        cv2.arrowedLine(bev, (c1, r1), (c2, r2), (0,255,255), 2, tipLength=0.3)

    # 翻转让“上=前”
    bev = cv2.flip(bev, 0)
    if not bev.flags['C_CONTIGUOUS']:
        bev = np.ascontiguousarray(bev)
    cv2.putText(bev, "BEV", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
    return bev

