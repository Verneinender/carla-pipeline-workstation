#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_2d.py

对离线保存的 2D 检测结果做评估（COCO 风格），目录布局要求：

  GT_ROOT/
    frames/<frame_idx>/
      rgb.png
      gt_2d_coco.json      # 或 ann_2d_coco.json（可通过 --gt-name 指定）
  DET_ROOT/
    frames/<frame_idx>/
      det_2d_coco.json     # YOLO 离线导出的检测（--save 模式）

支持的类别与 ID（与发送端/YOLO 保持一致）：
  0: vehicle, 1: bicycle, 2: motorcycle
  
# 基本用法（GT 与 DET 都是标准布局：/frames/<idx>/...）
python3 eval_offline.py \
  --gt-root   /path/to/GT_SAVE_ROOT \
  --det-root  /path/to/DET_SAVE_ROOT \
  --out-dir   /path/to/EVAL_OUT
# 只看 AP@0.5/0.75（关闭 coco 风格 10 个阈值）
python3 eval_2d.py --gt-root ... --det-root ... --out-dir ... --no-coco

输出：
  - 终端打印总览表与每类 AP/AR/F1
  - 保存到 --out-dir：
      summary.json         # 汇总 JSON（mAP, AP@0.5, AP@0.75, per-class）
      per_threshold.csv    # 各 IoU 阈值、各类的 AP/AR/F1（便于画图/对比）

"""

import os
import json
import argparse
from typing import Dict, List, Tuple
from collections import defaultdict, namedtuple
import numpy as np
import csv

# ---------------- 配置（与工程保持一致） ----------------
CATEGORIES = [
    {"id": 0, "name": "vehicle"},
    {"id": 1, "name": "bicycle"},
    {"id": 2, "name": "motorcycle"},
]
CAT_ID_TO_NAME = {c["id"]: c["name"] for c in CATEGORIES}
CAT_NAME_TO_ID = {c["name"]: c["id"] for c in CATEGORIES}
COCO_IOU_THR_LIST = [0.50 + 0.05*i for i in range(10)]  # 0.50:0.95, step=0.05


# ---------------- 工具函数 ----------------
def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def iou_xywh(a: np.ndarray, b: np.ndarray) -> float:
    """
    IoU for [x, y, w, h] (float). Return scalar IoU.
    """
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0

    area_a = max(0.0, aw) * max(0.0, ah)
    area_b = max(0.0, bw) * max(0.0, bh)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union

def filter_small_boxes(anns: List[Dict], min_side: int) -> List[Dict]:
    if min_side <= 0:
        return anns
    out = []
    for d in anns:
        x, y, w, h = d["bbox"]
        if w >= min_side and h >= min_side:
            out.append(d)
    return out


# ---------------- 数据读取 ----------------
def collect_frame_indices(root: str) -> List[int]:
    frames_dir = os.path.join(root, "frames")
    if not os.path.isdir(frames_dir):
        return []
    idxs = []
    for name in os.listdir(frames_dir):
        if name.isdigit():
            idxs.append(int(name))
    idxs.sort()
    return idxs

def find_gt_file(frame_dir: str, gt_name: str) -> str:
    """
    优先使用 --gt-name 指定的文件；如果不存在且 --gt-name=gt_2d_coco.json，则
    自动回退到 ann_2d_coco.json（兼容旧工程）。
    """
    cand = os.path.join(frame_dir, gt_name)
    if os.path.isfile(cand):
        return cand
    if gt_name == "gt_2d_coco.json":
        alt = os.path.join(frame_dir, "ann_2d_coco.json")
        if os.path.isfile(alt):
            return alt
    return ""  # not found

def load_per_frame(gt_root: str, det_root: str,
                   gt_name: str, det_name: str,
                   min_side_gt: int, min_side_det: int):
    """
    产出一个列表，每项是 (frame_idx, GT_annots, DET_annots)。
    其中 GT_annots / DET_annots 为同一格式的 list[dict]，字段：
      { "category_id": int, "bbox": [x,y,w,h], "score": (det 才有，gt 可无/忽略) }
    """
    gt_idxs = set(collect_frame_indices(gt_root))
    det_idxs = set(collect_frame_indices(det_root))
    common = sorted(gt_idxs & det_idxs)
    items = []

    miss_gt, miss_det = [], []
    for idx in sorted(gt_idxs - det_idxs):
        miss_det.append(idx)
    for idx in sorted(det_idxs - gt_idxs):
        miss_gt.append(idx)

    if miss_gt:
        print(f"[WARN] 有 {len(miss_gt)} 帧在 DET 中缺失 GT（将忽略这些帧）：{miss_gt[:10]}{'...' if len(miss_gt)>10 else ''}")
    if miss_det:
        print(f"[WARN] 有 {len(miss_det)} 帧在 GT 中缺失 DET（将忽略这些帧）：{miss_det[:10]}{'...' if len(miss_det)>10 else ''}")

    for idx in common:
        fr_gt = os.path.join(gt_root, "frames", f"{idx:06d}")
        fr_dt = os.path.join(det_root, "frames", f"{idx:06d}")

        gt_file = find_gt_file(fr_gt, gt_name)
        dt_file = os.path.join(fr_dt, det_name)

        if not (gt_file and os.path.isfile(gt_file)):
            # 没 GT，跳过
            continue
        if not os.path.isfile(dt_file):
            # 没 DET，跳过
            continue

        gt = load_json(gt_file)
        dt = load_json(dt_file)

        gt_anns = filter_small_boxes(gt.get("annotations", []), min_side_gt)
        det_anns = filter_small_boxes(dt.get("annotations", []), min_side_det)

        # 只保留合法类别
        gt_anns = [a for a in gt_anns if a.get("category_id") in CAT_ID_TO_NAME]
        det_anns = [a for a in det_anns if a.get("category_id") in CAT_ID_TO_NAME]

        items.append((idx, gt_anns, det_anns))
    return items


# ---------------- 评估核心（COCO 风格 AP/AR） ----------------
Det = namedtuple("Det", ["image_id", "category_id", "score", "bbox"])
Gt  = namedtuple("Gt",  ["image_id", "category_id", "bbox", "used"])

def prepare_flat_lists(items) -> Tuple[List[Gt], List[Det]]:
    gts: List[Gt] = []
    dts: List[Det] = []
    for idx, gt_anns, det_anns in items:
        for a in gt_anns:
            gts.append(Gt(image_id=idx, category_id=int(a["category_id"]),
                          bbox=np.asarray(a["bbox"], dtype=np.float32), used=False))
        for a in det_anns:
            dts.append(Det(image_id=idx, category_id=int(a["category_id"]),
                           score=float(a.get("score", 1.0)),
                           bbox=np.asarray(a["bbox"], dtype=np.float32)))
    return gts, dts

def compute_ap_ar(gts_all: List[Gt], dts_all: List[Det], iou_thr: float):
    """
    计算每个类别的 AP（COCO 方式：按 score 排序构造 PR 曲线后求面积）和 AR。
    返回：
      per_class = {cid: {"AP": float, "AR": float, "TP": int, "FP": int, "FN": int}}
      mAP = mean(AP over classes present in GT)
      mAR = mean(AR over classes present in GT)
    """
    per_class = {}
    gts_by_cat = defaultdict(list)
    dts_by_cat = defaultdict(list)
    for g in gts_all: gts_by_cat[g.category_id].append(g)
    for d in dts_all: dts_by_cat[d.category_id].append(d)

    aps, ars = [], []
    for cid in sorted(CAT_ID_TO_NAME.keys()):
        GTs = gts_by_cat.get(cid, [])
        DTs = dts_by_cat.get(cid, [])
        # 没有 GT，该类不计入 mAP 分母（COCO 也是如此）
        if len(GTs) == 0:
            per_class[cid] = {"AP": None, "AR": None, "TP": 0, "FP": 0, "FN": 0}
            continue

        # 拷贝一个“未匹配标志”数组
        gt_used = np.zeros(len(GTs), dtype=bool)

        # 按分数高->低排序
        DTs_sorted = sorted(DTs, key=lambda d: -d.score)

        tps, fps = [], []
        for d in DTs_sorted:
            # 找到同一张图片、IoU 最大的 GT 候选
            cand_idx = -1
            best_iou = 0.0
            for i, g in enumerate(GTs):
                if g.image_id != d.image_id: 
                    continue
                if gt_used[i]:
                    continue
                iou = iou_xywh(d.bbox, g.bbox)
                if iou >= iou_thr and iou > best_iou:
                    best_iou = iou
                    cand_idx = i
            if cand_idx >= 0:
                gt_used[cand_idx] = True
                tps.append(1)
                fps.append(0)
            else:
                tps.append(0)
                fps.append(1)

        tps = np.array(tps, dtype=np.float32)
        fps = np.array(fps, dtype=np.float32)
        tp_cum = np.cumsum(tps)
        fp_cum = np.cumsum(fps)

        # GT 总数
        npos = len(GTs)
        # 召回与精度
        rec = tp_cum / max(1, npos)
        prec = tp_cum / np.maximum(1, tp_cum + fp_cum)

        # COCO 计算 AP：先对 precision 取 envelope，再对 recall 积分
        # 保证单调性
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))
        for i in range(mpre.size - 1, 0, -1):
            mpre[i-1] = max(mpre[i-1], mpre[i])
        # 在各 recall 变化处累加面积
        idxs = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idxs + 1] - mrec[idxs]) * mpre[idxs + 1]))

        # AR：这里用最终召回（也可用不同 recall 下的平均，简化处理）
        ar = float(rec[-1]) if rec.size > 0 else 0.0

        TP = int(tp_cum[-1] if tp_cum.size > 0 else 0)
        FP = int(fp_cum[-1] if fp_cum.size > 0 else 0)
        FN = int(npos - TP)

        per_class[cid] = {"AP": ap, "AR": ar, "TP": TP, "FP": FP, "FN": FN}
        aps.append(ap)
        ars.append(ar)

    mAP = float(np.mean(aps)) if len(aps) > 0 else 0.0
    mAR = float(np.mean(ars)) if len(ars) > 0 else 0.0
    return per_class, mAP, mAR

def summarize_multi_iou(gts_all: List[Gt], dts_all: List[Det],
                        iou_thrs: List[float]) -> Dict:
    """
    多 IoU 阈值汇总（例如 COCO 10 个阈值 0.50:0.95）。
    返回 dict，包含:
      - per_iou: {thr: {"mAP":..., "mAR":..., "per_class":{cid:{AP,AR,TP,FP,FN}}}}
      - AP50, AP75
      - mAP (mean over iou_thrs)
    """
    report = {"per_iou": {}}
    ap50 = ap75 = None
    mAPs, mARs = [], []

    for thr in iou_thrs:
        per_class, mAP, mAR = compute_ap_ar(gts_all, dts_all, thr)
        report["per_iou"][f"{thr:.2f}"] = {
            "mAP": mAP, "mAR": mAR,
            "per_class": {
                str(cid): per_class[cid] for cid in per_class
            }
        }
        if abs(thr - 0.50) < 1e-6:
            ap50 = mAP
        if abs(thr - 0.75) < 1e-6:
            ap75 = mAP
        mAPs.append(mAP)
        mARs.append(mAR)

    report["AP50"] = ap50 if ap50 is not None else 0.0
    report["AP75"] = ap75 if ap75 is not None else 0.0
    report["mAP"] = float(np.mean(mAPs)) if mAPs else 0.0
    report["mAR"] = float(np.mean(mARs)) if mARs else 0.0
    return report


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-root",  type=str, required=True, help="GT 根目录（包含 frames/*）")
    ap.add_argument("--det-root", type=str, required=True, help="DET 根目录（包含 frames/*）")
    ap.add_argument("--gt-name",  type=str, default="gt_2d_coco.json",
                    help="GT 文件名（默认为 gt_2d_coco.json；若不存在自动回退 ann_2d_coco.json）")
    ap.add_argument("--det-name", type=str, default="det_2d_coco.json",
                    help="DET 文件名（默认为 det_2d_coco.json）")
    ap.add_argument("--out-dir",  type=str, required=True, help="评估输出目录")
    ap.add_argument("--min-side-gt",  type=int, default=5, help="GT 最小框边长过滤（像素），默认 5")
    ap.add_argument("--min-side-det", type=int, default=5, help="DET 最小框边长过滤（像素），默认 5")
    ap.add_argument("--coco", action="store_true", default=True,
                    help="使用 COCO 风格 10 个 IoU 阈值（0.50:0.95）。默认开启")
    ap.add_argument("--no-coco", action="store_false", dest="coco",
                    help="关闭 COCO 风格，仅评估 AP@0.50 与 AP@0.75")

    args = ap.parse_args()
    ensure_dir(args.out_dir)

    # 载入数据
    items = load_per_frame(args.gt_root, args.det_root,
                           args.gt_name, args.det_name,
                           args.min_side_gt, args.min_side_det)
    if not items:
        print("❌ 未找到可评估的公共帧（请检查 GT/DET 目录及文件名）。")
        return

    # 平铺
    gts_all, dts_all = prepare_flat_lists(items)

    # IoU 阈值配置
    if args.coco:
        iou_thrs = COCO_IOU_THR_LIST
    else:
        iou_thrs = [0.50, 0.75]

    # 评估
    report = summarize_multi_iou(gts_all, dts_all, iou_thrs)

    # 打印总览
    print("\n========== EVAL SUMMARY ==========")
    print(f"Frames: {len(items)}  GT: {len(gts_all)}  DET: {len(dts_all)}")
    print(f"mAP@[{'0.50:0.95' if args.coco else 'selected'}] = {report['mAP']:.4f}   mAR = {report['mAR']:.4f}")
    print(f"AP50 = {report['AP50']:.4f}   AP75 = {report['AP75']:.4f}")

    # 打印每类在 AP50 下的详细（也可改成 mAP）
    thr_key = "0.50" if "0.50" in report["per_iou"] else list(report["per_iou"].keys())[0]
    per_iou_cls = report["per_iou"][thr_key]["per_class"]

    print(f"\nPer-class @IoU={thr_key}")
    print("{:>12s} | {:>6s} | {:>6s} | {:>6s} | {:>6s} | {:>6s}".format(
        "class", "AP", "AR", "TP", "FP", "FN"
    ))
    print("-"*56)
    for cid in sorted(CAT_ID_TO_NAME.keys()):
        name = CAT_ID_TO_NAME[cid]
        stat = per_iou_cls.get(str(cid), {"AP": None, "AR": None, "TP": 0, "FP": 0, "FN": 0})
        AP = stat["AP"]; AR = stat["AR"]; TP = stat["TP"]; FP = stat["FP"]; FN = stat["FN"]
        APs = f"{AP:.4f}" if AP is not None else "  n/a"
        ARs = f"{AR:.4f}" if AR is not None else "  n/a"
        print("{:>12s} | {:>6s} | {:>6s} | {:>6d} | {:>6d} | {:>6d}".format(
            name, APs, ARs, TP, FP, FN
        ))

    # 保存 JSON 报告
    json_path = os.path.join(args.out_dir, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n✅ 写入 {json_path}")

    # 保存 per_threshold.csv 方便画图/对比
    csv_path = os.path.join(args.out_dir, "per_threshold.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 表头：thr, mAP, mAR, 以及每类 AP/AR
        header = ["IoU", "mAP", "mAR"]
        for cid in sorted(CAT_ID_TO_NAME.keys()):
            cname = CAT_ID_TO_NAME[cid]
            header += [f"AP_{cname}", f"AR_{cname}"]
        writer.writerow(header)

        for thr_key, val in report["per_iou"].items():
            row = [thr_key, f"{val['mAP']:.6f}", f"{val['mAR']:.6f}"]
            per_cls = val["per_class"]
            for cid in sorted(CAT_ID_TO_NAME.keys()):
                stat = per_cls.get(str(cid), {"AP": None, "AR": None})
                ap = stat["AP"]; ar = stat["AR"]
                row += [("" if ap is None else f"{ap:.6f}"),
                        ("" if ar is None else f"{ar:.6f}")]
            writer.writerow(row)
    print(f"✅ 写入 {csv_path}\n")


if __name__ == "__main__":
    main()

