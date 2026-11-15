# -*- coding: utf-8 -*-
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2

VEHICLE_TAGS = {13,14,15,16,18,19}
CLASS_MAP = {13:2,14:0,15:0,16:0,18:1,19:2}# 0=vehicle,1=bicycle,2=motorcycle
CLASS_RULE = {
    0: dict(min_w=10, min_h=10, vis=0.50, core=0.45, min_area_base=150.0, area_slope=0.25, edge_margin_px=3),    
    1: dict(min_w=6,  min_h=6,  vis=0.36, core=0.30, min_area_base=60.0,  area_slope=0.22, edge_margin_px=2),
    2: dict(min_w=5,  min_h=5,  vis=0.26, core=0.24, min_area_base=35.0,  area_slope=0.18, edge_margin_px=2),
}

def decode_instance_raw(inst_bgra: np.ndarray)->Tuple[np.ndarray,np.ndarray]:
    B = inst_bgra[...,0].astype(np.uint16)
    G = inst_bgra[...,1].astype(np.uint16)
    R = inst_bgra[...,2].astype(np.uint8)
    inst = (G<<8) | B
    return R, inst

def est_dist_from_box(y1:int, y2:int, fy:float, ref_h:float)->float:
    h = max(1, (y2 - y1 + 1))
    return float(ref_h * (fy / h))

def depth_to_meters_points(depth_bgra: np.ndarray, ys: np.ndarray, xs: np.ndarray, far_m: float) -> np.ndarray:
    rows = depth_bgra[ys, xs, :]
    B = rows[:,0].astype(np.float32)/255.0
    G = rows[:,1].astype(np.float32)/255.0
    R = rows[:,2].astype(np.float32)/255.0
    meters = (R + G/256.0 + B/(256.0*256.0)) * far_m
    return meters

def sample_depth_median_mask(depth_bgra: np.ndarray, ys: np.ndarray, xs: np.ndarray,
                             max_samples:int, min_samples:int, far_m:float) -> Optional[float]:
    n_all = ys.size
    if n_all < min_samples: return None
    step = max(1, n_all // max_samples)
    ys_s = ys[::step][:max_samples]
    xs_s = xs[::step][:max_samples]
    if ys_s.size < min_samples: return None
    vals = depth_to_meters_points(depth_bgra, ys_s, xs_s, far_m)
    if vals.size == 0: return None
    return float(np.median(vals))

def nms_classwise(dets: List[Dict], iou_thr: float) -> List[Dict]:
    if not dets: return dets
    out=[]; from collections import defaultdict
    buckets=defaultdict(list)
    def iou(a,b):
        ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
        ix1,iy1=max(ax1,bx1),max(ay1,by1); ix2,iy2=min(ax2,bx2),min(ay2,by2)
        if ix2<ix1 or iy2<iy1: return 0.0
        inter=(ix2-ix1+1)*(iy2-iy1+1)
        aarea=(ax2-ax1+1)*(ay2-ay1+1); barea=(bx2-bx1+1)*(by2-by1+1)
        return inter/max(1.0,(aarea+barea-inter))
    for d in dets: buckets[d["category_id"]].append(d)
    for cls, arr in buckets.items():
        arr = sorted(arr, key=lambda d:(d["bbox"][2]-d["bbox"][0]+1)*(d["bbox"][3]-d["bbox"][1]+1), reverse=True)
        keep=[]
        while arr:
            m = arr.pop(0); keep.append(m)
            arr = [d for d in arr if iou(m["bbox"], d["bbox"]) < iou_thr]
        out.extend(keep)
    return out

def detect_boxes(inst_bgra: np.ndarray, depth_bgra: Optional[np.ndarray], cfg, fx, fy) -> List[Dict]:
    class_tag, inst_id = decode_instance_raw(inst_bgra)
    H, W = inst_id.shape
    veh_mask_all = np.isin(class_tag, list(VEHICLE_TAGS))
    uniq_ids = np.unique(inst_id[veh_mask_all])
    boxes=[]
    for uid in uniq_ids.tolist():
        if uid==0: continue
        mask = (inst_id==uid) & veh_mask_all
        if not mask.any(): continue
        cls_vals = class_tag[mask]
        if cls_vals.size==0: continue
        maj_cls = int(np.bincount(cls_vals).argmax())
        if maj_cls not in VEHICLE_TAGS: continue
        cls_id = CLASS_MAP.get(maj_cls, 0)
        rule = CLASS_RULE[cls_id]

        # 小目标 mask 轻微膨胀（帮助自行车/摩托车）
        if cls_id in (1,2):
            kernel = np.ones((3,3), np.uint8)
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)

        ys, xs = np.where(mask)
        if xs.size==0: continue
        y1, y2 = int(ys.min()), int(ys.max())
        x1, x2 = int(xs.min()), int(xs.max())

        # ★ 全局像素短边过滤（不看距离）
        w = x2 - x1 + 1; h = y2 - y1 + 1
        if min(w, h) < int(getattr(cfg, "min_box_side_px", 20)):
            continue

        # 轻微外扩
        pw = max(1, int(w * 0.03)); ph = max(1, int(h * 0.03))
        x1 = max(0, x1 - pw); y1 = max(0, y1 - ph)
        x2 = min(W-1, x2 + pw); y2 = min(H-1, y2 + ph)
        w = x2 - x1 + 1; h = y2 - y1 + 1
        box_area = max(1, w*h)

        visible_ratio = float(mask.sum()) / float(box_area)

        # 距离估计（像素 & 深度）
        z_pix = est_dist_from_box(y1,y2, fy, cfg.ref_car_h_m)
        z_est = z_pix
        if (depth_bgra is not None) and (z_pix >= cfg.depth_near_only_pix):
            z_dep = sample_depth_median_mask(
                depth_bgra, ys, xs, cfg.depth_mask_samples, cfg.depth_min_samples, cfg.depth_far_m
            )
            if z_dep is not None and z_dep > 0.1:
                z_est = min(z_pix, z_dep * cfg.depth_scale_up)

        # 距离过滤
        if z_est > cfg.max_det_dist_m: 
            continue

        # 尺寸与自适应面积/可见率
        if w < rule["min_w"] or h < rule["min_h"]: 
            continue
        if cls_id in (1,2):
            if z_est < 25.0:
                rule_vis = max(0.12, rule["vis"] - 0.06)
                rule_core = max(0.10, rule["core"] - 0.06)
                min_area = int(max(1.0, 0.7 * (rule["min_area_base"] + rule["area_slope"] * z_est)))
            else:
                rule_vis = rule["vis"]; rule_core = rule["core"]
                min_area = int(max(1.0, rule["min_area_base"] + rule["area_slope"] * z_est))
        else:
            rule_vis = rule["vis"]; rule_core = rule["core"]
            min_area = int(max(1.0, rule["min_area_base"] + rule["area_slope"] * z_est))
        if box_area < min_area: 
            continue

        # 核心区域比
        cx = (x1 + x2)//2; cy = (y1 + y2)//2
        half_w = max(1, int(w * 0.6 * 0.5)); half_h = max(1, int(h * 0.6 * 0.5))
        mid_x1 = max(cx - half_w, 0); mid_x2 = min(cx + half_w, W-1)
        mid_y1 = max(cy - half_h, 0); mid_y2 = min(cy + half_h, H-1)
        core_area = (mid_x2 - mid_x1 + 1) * (mid_y2 - mid_y1 + 1)
        core_ratio = float(mask[mid_y1:mid_y2+1, mid_x1:mid_x2+1].sum()) / float(max(1,core_area))

        if (visible_ratio < rule_vis) or (core_ratio < rule_core):
            # 近处的车给一点豁免
            if not (z_est < 15.0 and h >= rule.get("min_h",4) and w >= rule.get("min_w",4)):
                continue

        boxes.append(dict(
            bbox=[int(x1),int(y1),int(x2),int(y2)],
            category_id=int(cls_id),
            area=int(box_area),
            inst_id=int(uid),
            depth_est=float(z_est)
        ))
    return boxes

