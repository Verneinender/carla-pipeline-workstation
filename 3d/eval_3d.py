#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, math, glob, argparse
from collections import defaultdict

# 固定类别与顺序（表格行顺序）
CLS_ID_TO_NAME = {0: "Car", 1: "Pedestrian", 2: "Cyclist"}
CLS_NAME_TO_ID = {"Car": 0, "Pedestrian": 1, "Cyclist": 2,
                  "car": 0, "pedestrian": 1, "cyclist": 2}
# 输出顺序与示例一致：Car, Cyclist, Pedestrian
TABLE_ORDER = [0, 2, 1]

# ==========================
#  BEV & 3D IoU 工具函数
# ==========================
def rot_box_corners_2d(cx, cy, dx, dy, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = dx * 0.5, dy * 0.5
    pts = [(+hx, +hy), (-hx, +hy), (-hx, -hy), (+hx, -hy)]
    out = []
    for x, y in pts:
        xr = c * x - s * y + cx
        yr = s * x + c * y + cy
        out.append((xr, yr))
    return out  # [(x,y), x4]

def poly_area(poly):
    if not poly:
        return 0.0
    area = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5

def clip_poly(subject, clipper):
    # Sutherland–Hodgman
    def inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0.0
    def intersection(p1, p2, a, b):
        x1, y1 = p1; x2, y2 = p2
        x3, y3 = a;  x4, y4 = b
        den = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(den) < 1e-12:
            return p2
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / den
        return (x1 + t*(x2-x1), y1 + t*(y2-y1))

    output = subject[:]
    for i in range(len(clipper)):
        a = clipper[i]
        b = clipper[(i+1) % len(clipper)]
        input_list = output
        output = []
        if not input_list:
            return []
        S = input_list[-1]
        for E in input_list:
            if inside(E, a, b):
                if inside(S, a, b):
                    output.append(E)
                else:
                    output.append(intersection(S, E, a, b))
                    output.append(E)
            else:
                if inside(S, a, b):
                    output.append(intersection(S, E, a, b))
            S = E
    return output

def bev_inter_union(a, b):
    # a,b: (cx,cy,cz, dx,dy,dz, yaw)
    (cx1, cy1, _, dx1, dy1, _, yaw1) = a
    (cx2, cy2, _, dx2, dy2, _, yaw2) = b
    ca = rot_box_corners_2d(cx1, cy1, dx1, dy1, yaw1)
    cb = rot_box_corners_2d(cx2, cy2, dx2, dy2, yaw2)
    inter_poly = clip_poly(ca, cb)
    inter = poly_area(inter_poly)
    if inter <= 0.0:
        return 0.0, dx1 * dy1 + dx2 * dy2
    area1 = dx1 * dy1
    area2 = dx2 * dy2
    union = area1 + area2 - inter
    return inter, union

def iou_bev(a, b):
    inter, union = bev_inter_union(a, b)
    if union <= 0:
        return 0.0
    return inter / union

def height_overlap_1d(z1, h1, z2, h2):
    z1_min, z1_max = z1 - h1*0.5, z1 + h1*0.5
    z2_min, z2_max = z2 - h2*0.5, z2 + h2*0.5
    return max(0.0, min(z1_max, z2_max) - max(z1_min, z2_min))

def iou_3d(a, b):
    # BEV 交并 * 高度重叠
    inter_bev, _ = bev_inter_union(a, b)
    if inter_bev <= 0.0:
        return 0.0
    z_over = height_overlap_1d(a[2], a[5], b[2], b[5])
    if z_over <= 0.0:
        return 0.0
    inter_vol = inter_bev * z_over
    vol1 = a[3] * a[4] * a[5]
    vol2 = b[3] * b[4] * b[5]
    union_vol = vol1 + vol2 - inter_vol
    if union_vol <= 0.0:
        return 0.0
    return inter_vol / union_vol

# ==========================
#  读取 JSON（与你格式对齐）
# ==========================
def load_gt(path):
    # 你的 GT: {"boxes":[{"cls":int,"center":[x,y,z],"size":[dx,dy,dz],"yaw":float}, ...]}
    with open(path, 'r') as f:
        data = json.load(f)
    gts = []
    for b in data.get("boxes", []):  # ← 关键：使用 boxes
        cid = int(b.get("cls", 0))
        cx, cy, cz = b["center"]
        dx, dy, dz = b["size"]
        yaw = float(b["yaw"])
        gts.append({
            "class_id": cid,
            "box": [cx, cy, cz, dx, dy, dz, yaw],
        })
    return gts

def load_det(path):
    # 你的 Det: {"detections":[{"class":"Car","score":..,"box":[cx,cy,cz,dx,dy,dz,yaw]}, ...]}
    with open(path, 'r') as f:
        data = json.load(f)
    dets = []
    for d in data.get("detections", []):
        cname = d.get("class", "Car")
        cid = CLS_NAME_TO_ID.get(cname, None)
        if cid is None:
            continue
        score = float(d.get("score", 1.0))
        cx, cy, cz, dx, dy, dz, yaw = d["box"]
        dets.append({
            "class_id": cid,
            "score": score,
            "box": [cx, cy, cz, dx, dy, dz, yaw],
        })
    dets.sort(key=lambda x: -x["score"])
    return dets

# ==========================
#  匹配 + PR/AP/F1
# ==========================
def match_one_frame(gts, dets, iou_thr, mode="bev"):
    used = [False] * len(gts)
    matches = []
    fps = []
    iou_fn = iou_bev if mode == "bev" else iou_3d

    for di, det in enumerate(dets):
        cls = det["class_id"]
        best_iou, best_gi = 0.0, -1
        for gi, gt in enumerate(gts):
            if used[gi]:
                continue
            if gt["class_id"] != cls:
                continue
            iou = iou_fn(det["box"], gt["box"])
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0 and best_iou >= iou_thr:
            used[best_gi] = True
            matches.append((di, best_gi, best_iou))
        else:
            fps.append(di)

    fns = [gi for gi, u in enumerate(used) if not u]
    return matches, fps, fns

def voc11_ap(rec, prec):
    ap = 0.0
    for t in [i/10 for i in range(11)]:
        p = 0.0
        for r, pr in zip(rec, prec):
            if r >= t:
                p = max(p, pr)
        ap += p
    return ap / 11.0

def best_f1_from_pr(rec, prec):
    best = 0.0
    for p, r in zip(prec, rec):
        denom = (p + r)
        if denom > 0:
            f1 = 2 * p * r / denom
            if f1 > best:
                best = f1
    return best

# ==========================
#  评估主逻辑
# ==========================
def collect_pairs(gt_root, det_root):
    pairs = []
    gt_list = sorted(glob.glob(os.path.join(gt_root, "*/gt_3d.json")))
    for g in gt_list:
        frame = os.path.basename(os.path.dirname(g))
        d = os.path.join(det_root, frame, "det_3d.json")
        if os.path.exists(d):
            pairs.append((g, d))
    return pairs

def evaluate_dataset(pairs, iou_thr=0.5, mode="bev"):
    # 统计
    gt_cnt = defaultdict(int)   # per class
    det_cnt = defaultdict(int)  # per class
    per_class_scores = {0: [], 1: [], 2: []}  # list of (score, is_tp)

    # 遍历帧
    for gt_path, det_path in pairs:
        gts = load_gt(gt_path)
        dets = load_det(det_path)
        # 计数
        for g in gts:
            gt_cnt[g["class_id"]] += 1
        for d in dets:
            det_cnt[d["class_id"]] += 1

        matches, fps, fns = match_one_frame(gts, dets, iou_thr, mode=mode)
        matched_det_idx = set(di for di, _, _ in matches)

        # TP
        for di, gi, iou in matches:
            cid = dets[di]["class_id"]
            per_class_scores[cid].append((dets[di]["score"], 1))
        # FP
        for di, d in enumerate(dets):
            if di not in matched_det_idx:
                cid = d["class_id"]
                per_class_scores[cid].append((d["score"], 0))

    # 逐类 PR、AP、BestF1
    per_class_result = {}
    ap_list = []
    for cid in [0, 1, 2]:
        N_gt = gt_cnt.get(cid, 0)
        N_det = det_cnt.get(cid, 0)

        if N_gt == 0:
            per_class_result[cid] = {"AP": 0.0, "BestF1": 0.0, "gt": N_gt, "det": N_det}
            ap_list.append(0.0)
            continue

        scores = sorted(per_class_scores[cid], key=lambda x: -x[0])
        tp_c, fp_c = 0, 0
        prec, rec = [], []
        for score, is_tp in scores:
            if is_tp: tp_c += 1
            else:     fp_c += 1
            prec.append(tp_c / max(1, tp_c + fp_c))
            rec.append(tp_c / N_gt)

        ap = voc11_ap(rec, prec) if scores else 0.0
        best_f1 = best_f1_from_pr(rec, prec) if scores else 0.0
        ap_list.append(ap)
        per_class_result[cid] = {"AP": ap, "BestF1": best_f1, "gt": N_gt, "det": N_det}

    mAP = sum(ap_list) / len(ap_list) if ap_list else 0.0
    return per_class_result, mAP

def format_block(mode, iou_thr, frames, per_class_result, mAP):
    lines = []
    lines.append(f"Eval mode = {mode}, IoU = {iou_thr:.1f}, frames = {frames}")
    header = f"{'Class':<18}{'#GT':>6}{'#Det':>7}{'AP':>9}{'BestF1':>9}"
    lines.append(header)
    for cid in TABLE_ORDER:
        name = CLS_ID_TO_NAME[cid]
        r = per_class_result[cid]
        lines.append(f"{name:<18}{r['gt']:>6}{r['det']:>7}{r['AP']:>9.3f}{r['BestF1']:>9.3f}")
    lines.append("-" * 50)
    lines.append(f"mAP = {mAP:.3f}")
    return "\n".join(lines)

def save_results(out_dir, iou_thr, frames, bev_res, bev_map, d3_res, d3_map):
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "eval.txt")
    json_path = os.path.join(out_dir, "eval.json")

    bev_block = format_block("bev", iou_thr, frames, bev_res, bev_map)
    d3_block  = format_block("3d",  iou_thr, frames, d3_res,  d3_map)

    with open(txt_path, "w") as f:
        f.write(bev_block + "\n")
        f.write(d3_block  + "\n")
        f.write("[OK] 评估结果已保存：\n")
        f.write(f"- {txt_path}\n- {json_path}\n")

    payload = {
        "IoU": iou_thr,
        "frames": frames,
        "bev": {
            "per_class": {CLS_ID_TO_NAME[c]: bev_res[c] for c in [0,1,2]},
            "mAP": bev_map
        },
        "3d": {
            "per_class": {CLS_ID_TO_NAME[c]: d3_res[c] for c in [0,1,2]},
            "mAP": d3_map
        }
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(bev_block)
    print(d3_block)
    print("[OK] 评估结果已保存：")
    print(f"- {txt_path}")
    print(f"- {json_path}")

def main():
    parser = argparse.ArgumentParser(
        description="KITTI-style 3D detection evaluation (BEV & 3D together)"
    )
    parser.add_argument("--iou", type=float, default=0.5, help="统一 IoU 阈值（默认 0.5）")
    parser.add_argument("--gt-root", type=str, required=True, help="GT 根目录（…/frames）")
    parser.add_argument("--det-root", type=str, required=True, help="DET 根目录（…/frames）")
    parser.add_argument("--out-dir", type=str, required=True, help="输出评估目录")
    args = parser.parse_args()

    pairs = collect_pairs(args.gt_root, args.det_root)
    if not pairs:
        print("未找到可评估的帧对（需要 frames/000xxx/gt_3d.json 与 det_3d.json）。")
        return

    bev_res, bev_map = evaluate_dataset(pairs, iou_thr=args.iou, mode="bev")
    d3_res,  d3_map  = evaluate_dataset(pairs, iou_thr=args.iou, mode="3d")

    save_results(args.out_dir, args.iou, len(pairs), bev_res, bev_map, d3_res, d3_map)

if __name__ == "__main__":
    main()

