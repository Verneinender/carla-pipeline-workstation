#!/usr/bin/env python3
"""步骤 7e：用旧的 legacy/2d/eval_2d.py 对我们的 AP 做第三方交叉校验（只校验 vehicle）。

用法：
    python scripts/07_legacy_crosscheck.py [--jobs data/cosmos_jobs/smoke] [--dets data/step7/detections] \\
        [--out data/step7/legacy_check] [--min-score 0.05]

三方实现、同一份输入
--------------------
- 我们的 evaluation.metrics.coco_ap（COCO 101 点插值，逐行照抄 pycocotools）；
- pycocotools 的 COCOeval（bbox，areaRng all，maxDets 100）；
- Yue Chen 原始代码 legacy/2d/eval_2d.py，**原样**用 subprocess 运行，不改一行（不 import 它，避免误改其全局状态）。

输入对三方完全相同：每段视频、vehicle 类，**只用非忽略真值**（忽略真值整个不导出），和**全部** vehicle 检测
（分数 ≥ --min-score，默认 0.05，即推理时写进文件的全部框）。eval_2d.py 没有"忽略区域"的概念，所以这里三方都
不用忽略规则：落在两轮车、太小目标等忽略区域上的检测在三方都算 FP。因此本脚本的 AP 比 07_eval_labels.py
报告里（带忽略区域）的 AP 偏低或相等，两者不能直接比——本脚本只回答"同一份输入，三个实现算得一样吗"。

eval_2d.py 的输入布局（读它的 load_per_frame 确认）：
    <root>/gt/frames/<k:06d>/gt_2d_coco.json   {"annotations": [{"category_id": 0, "bbox": [x, y, w, h]}]}
    <root>/det/frames/<k:06d>/det_2d_coco.json {"annotations": [{"category_id": 0, "bbox": [x, y, w, h], "score": s}]}
- 类别 id：它的 CATEGORIES 只有 0 vehicle、1 bicycle、2 motorcycle，不在表里的类别会被"只保留合法类别"过滤掉。
  **没有 person**，所以 person 类无法用它校验，只校验 vehicle（id 0）。
- 它只评估 gt 和 det **都有目录**的帧（collect_frame_indices 取交集）。所以没有真值、或没有检测的帧也必须写
  一个空 annotations 的文件，否则那一帧的 FP（或漏检）会被悄悄丢掉。
- 运行时传 --min-side-gt 0 --min-side-det 0，关掉它默认的"边长 < 5 像素就丢"的过滤，保证三方输入一致。
- bbox 是 [x, y, w, h]，w = x2 − x1（连续像素坐标，与我们的 [x1, y1, x2, y2] 一一对应，不加 1）。

预期差异从哪来（读 eval_2d.py 的 compute_ap_ar）
----------------------------------------------
1. **插值方式（主要差异）**。eval_2d 用全点插值（PASCAL VOC 2010 之后的做法）：在 PR 序列两端补
   (recall 0, precision 0) 和 (recall 1, precision 0)，precision 取从右往左的包络，再在 recall 变化处累加
   Δrecall × 包络 precision，即对阶梯函数 p(r) 精确积分。COCO 在 r = 0, 0.01, …, 1 这 101 个点上取同一个
   p(r)（recall ≥ r 时能达到的最大 precision）求平均。两者用的是同一个 p(r)，只是"积分"和"101 点平均"的差别。
   上界：p(r) 单调不增，101 点平均与积分都夹在左黎曼和 Σ_{k=0..99} p(k/100)/100 与右黎曼和
   Σ_{k=1..100} p(k/100)/100 之间，两个黎曼和相差 (p(0) − p(1))/100，所以
       |AP_101 − AP_全点| ≤ (p(0) − p(1)) / 100 ≤ 0.01   （每个 IoU 阈值）。
   本脚本把我们自己的 PR 曲线用全点插值再算一遍（float64，列 "ours_allpt"），如果它与 eval_2d 一致到 float32
   精度，就说明配对完全相同，legacy 与 ours 的差别全部来自插值。
2. **float32**。eval_2d 把框读成 float32，IoU、累计 TP/FP、precision、recall 都在 float32 里算：
   AP 带约 1e-7 的噪声；IoU 离阈值 1e-6 以内的配对可能判得不一样（本脚本数出这样的配对有几个，列 near_thr）。
3. **IoU 平局**。eval_2d 用 ``iou > best_iou``，同一检测与两个真值 IoU 完全相同时取第一个真值，COCO 取最后一个。
   贪心下这可能改变后面检测的配对；真实数据里几乎不会出现（本脚本数出来，列 iou_ties）。
4. **没有 maxDets 上限**。COCO 每帧只取分数最高的 100 个检测；eval_2d 不截断。检测器每帧最多输出 100 个框
   （所有类别合计，detections_per_img = 100），vehicle 每帧不可能超过 100，上限不起作用（列 max_det/frame 核对）。
5. **排序与平局**。eval_2d 用 Python 的 sorted（稳定排序），输入是"按帧号、帧内按文件顺序"展平的列表；
   COCO 先帧内 mergesort、再跨帧 mergesort，平局顺序相同。eval_2d 跨帧一起贪心，但真值按 image_id 隔开，
   每帧内部的处理顺序与 COCO 一样，所以配对相同。
6. **阈值写法**。eval_2d 用 0.50 + 0.05·i，我们与 pycocotools 用 linspace；末位可能差一个 ulp，只在 IoU
   恰好等于阈值时有影响（被第 2 条的 near_thr 计数覆盖）。
7. **没有真值的视频**（carla__pedestrian_crossing_0000 的 vehicle）。eval_2d 记该类 AP = None、总 mAP = 0.0；
   我们记 nan，pycocotools 记 −1。这类视频只列出、不比较。

输出（--out 目录）：每段视频一个子目录（gt/、det/ 是给 eval_2d 的输入，legacy_out/ 是它的 summary.json 与
per_threshold.csv），以及 crosscheck.csv（每段视频 × 每个 IoU 阈值的三方 AP 与差值）。终端打印对照表。
不需要 CARLA 服务器，也不需要 GPU。
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from evaluation import metrics as M
from evaluation.detections import frame_det_arrays, read_detections
from evaluation.gt import frame_arrays, load_job_gt
from evaluation.inputs import InputError, check_header_against_job, job_for_header, load_jobs, video_name

ROOT = Path(__file__).resolve().parents[1]
LEGACY_EVAL = ROOT / "legacy" / "2d" / "eval_2d.py"
LEGACY_VEHICLE_ID = 0            # eval_2d.py 的 CATEGORIES：0 vehicle、1 bicycle、2 motorcycle（没有 person）
CHECK_CLASS = "vehicle"          # 只能校验这一类，理由见模块说明
GT_NAME, DET_NAME = "gt_2d_coco.json", "det_2d_coco.json"   # eval_2d.py 的 --gt-name / --det-name 默认值
NEAR_THR_TOL = 1e-6              # float32 下 IoU 的相对误差约 1e-7，离阈值 1e-6 以内的配对视为"可能被 float32 翻转"

# 一帧：(真值 (N,4) [x1,y1,x2,y2]，检测 (M,4) [x1,y1,x2,y2]，检测分数 (M,))。真值已去掉忽略的，三方共用。
Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]


# --------------------------------------------------------------------------
# 导出成 eval_2d.py 的目录布局
# --------------------------------------------------------------------------
def xyxy_to_legacy_anns(boxes: np.ndarray, scores: Optional[np.ndarray] = None) -> List[dict]:
    """[x1, y1, x2, y2]（连续像素坐标）→ eval_2d.py 的注释列表，bbox 为 [x, y, w, h]，w = x2 − x1。

    scores 为 None 时是真值（eval_2d 不读真值的 score），否则每个注释带 "score"。
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    anns = []
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        ann = {"category_id": LEGACY_VEHICLE_ID, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]}
        if scores is not None:
            ann["score"] = float(scores[i])
        anns.append(ann)
    return anns


def export_legacy_layout(root: str, frames: Sequence[Frame]) -> Tuple[str, str]:
    """把每帧的真值与检测写成 eval_2d.py 要的目录布局，返回 (gt_root, det_root)。

    每一帧都写，包括没有真值或没有检测的帧（写空列表）：eval_2d 只评估 gt 与 det 都有目录的帧，
    缺一边的帧会被整帧丢掉，那一帧的 FP 或漏检就不算了。
    不删除任何已有文件：如果目录里已有比这次更多的帧（上次导出的残留），直接报错，免得残留帧混进评估。
    """
    gt_root, det_root = os.path.join(root, "gt"), os.path.join(root, "det")
    expected = {f"{k:06d}" for k in range(len(frames))}
    for r in (gt_root, det_root):
        existing = os.path.join(r, "frames")
        if os.path.isdir(existing):
            stale = sorted(n for n in os.listdir(existing) if n.isdigit() and n not in expected)
            if stale:
                raise SystemExit(f"{existing} 里有这次不会写的帧 {stale[:5]}…（上次导出的残留），"
                                 f"请换一个 --out 或手动删掉该目录")
    for k, (gt_boxes, det_boxes, det_scores) in enumerate(frames):
        for r, name, anns in ((gt_root, GT_NAME, xyxy_to_legacy_anns(gt_boxes)),
                              (det_root, DET_NAME, xyxy_to_legacy_anns(det_boxes, det_scores))):
            d = os.path.join(r, "frames", f"{k:06d}")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                json.dump({"annotations": anns}, f)   # json 写 float 用 repr，来回无损
    return gt_root, det_root


def run_legacy(gt_root: str, det_root: str, out_dir: str) -> dict:
    """原样运行 legacy/2d/eval_2d.py（sys.executable，即当前 conda 环境的 python），返回它的 summary.json。

    关掉它的最小边长过滤（--min-side-gt 0 --min-side-det 0）。它打印 emoji，所以给子进程指定 UTF-8 输出，
    免得在非 UTF-8 的终端里报 UnicodeEncodeError——这是改运行环境，不是改它的代码。
    """
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.json")
    t0 = time.time()
    cmd = [sys.executable, str(LEGACY_EVAL), "--gt-root", gt_root, "--det-root", det_root,
           "--out-dir", out_dir, "--min-side-gt", "0", "--min-side-det", "0"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"eval_2d.py 失败（返回码 {proc.returncode}）：\n{proc.stdout}\n{proc.stderr}")
    # 找不到公共帧时它只打印一行就返回 0、不写 summary.json；用修改时间防止读到上一次的旧文件
    if not os.path.isfile(summary_path) or os.path.getmtime(summary_path) < t0 - 1.0:
        raise RuntimeError(f"eval_2d.py 没有写出新的 {summary_path}，它的输出：\n{proc.stdout}")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    # 它的两个输出文件应当一致：per_threshold.csv 是同一批数字保留 6 位小数，逐阈值核对 vehicle 的 AP
    with open(os.path.join(out_dir, "per_threshold.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ap_json = summary["per_iou"][row["IoU"]]["per_class"][str(LEGACY_VEHICLE_ID)]["AP"]
            ap_csv = row["AP_vehicle"]
            if (ap_json is None) != (ap_csv == "") or (ap_json is not None and abs(float(ap_csv) - ap_json) > 1e-6):
                raise RuntimeError(f"eval_2d 的 summary.json 与 per_threshold.csv 在 IoU {row['IoU']} 不一致："
                                   f"{ap_json} vs {ap_csv!r}")
    return summary


def legacy_vehicle_stats(summary: dict) -> Dict[str, np.ndarray]:
    """从 eval_2d 的 summary.json 取 vehicle 类在 10 个阈值上的 AP、TP、FP（按阈值顺序）。

    它的键是 f"{thr:.2f}"，thr = 0.50 + 0.05·i。没有 vehicle 真值时 AP 是 None，这里记 nan。
    """
    keys = sorted(summary["per_iou"], key=float)
    ap, tp, fp = [], [], []
    for key in keys:
        stat = summary["per_iou"][key]["per_class"][str(LEGACY_VEHICLE_ID)]
        ap.append(np.nan if stat["AP"] is None else stat["AP"])
        tp.append(stat["TP"])
        fp.append(stat["FP"])
    return {"iou": np.array([float(k) for k in keys]), "AP": np.array(ap, dtype=np.float64),
            "TP": np.array(tp), "FP": np.array(fp)}


# --------------------------------------------------------------------------
# 我们自己的两种算法 + pycocotools
# --------------------------------------------------------------------------
def all_point_ap(precision: np.ndarray, recall: np.ndarray) -> float:
    """全点插值 AP（eval_2d.compute_ap_ar 的公式，用 float64 重算）。

    两端补 (recall 0, precision 0)、(recall 1, precision 0)；precision 取从右往左的包络；
    在 recall 变化的位置 i 累加 (mrec[i+1] − mrec[i]) × mpre[i+1]。即对阶梯函数 p(r) 精确积分。
    """
    mrec = np.concatenate(([0.0], np.asarray(recall, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.asarray(precision, dtype=np.float64), [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def interp_gap_bound(precision: np.ndarray, recall: np.ndarray) -> float:
    """|AP_101 − AP_全点| 的上界 (p(0) − p(1)) / 100，p(r) = recall ≥ r 时的最大 precision（包络）。

    p(0) 是包络在第一个检测处的值；recall 到不了 1 时 p(1) = 0。证明见模块说明第 1 条。
    """
    if len(precision) == 0:
        return 0.0
    envelope = np.maximum.accumulate(np.asarray(precision, dtype=np.float64)[::-1])[::-1]
    i1 = int(np.searchsorted(recall, 1.0, side="left"))
    p1 = envelope[i1] if i1 < len(envelope) else 0.0
    return float((envelope[0] - p1) / 100)


def ours_stats(frames: Sequence[Frame], iou_thrs: np.ndarray = M.COCO_IOU_THRS) -> Dict[str, object]:
    """我们的 coco_ap（被校验的对象），外加同一份配对的全点 AP、插值差异上界和 TP / FP 计数（诊断用）。"""
    coco_inputs = [(g, np.zeros(len(g), bool), d, s) for g, d, s in frames]
    res = M.coco_ap(coco_inputs, iou_thrs=iou_thrs)
    allpt, bound, tp, fp = [], [], [], []
    for thr in iou_thrs:
        matches = [M.match_frame(g, ig, d, s, thr) for g, ig, d, s in coco_inputs]
        curve = M.accumulate(matches)
        has_gt = curve.num_gt > 0
        allpt.append(all_point_ap(curve.precision, curve.recall) if has_gt else np.nan)
        bound.append(interp_gap_bound(curve.precision, curve.recall) if has_gt else np.nan)
        status = np.concatenate([m.det_status for m in matches]) if matches else np.zeros(0)
        tp.append(int(np.sum(status == M.TP)))
        fp.append(int(np.sum(status == M.FP)))
    return {"AP_per_iou": res["AP_per_iou"], "AP": res["AP"], "num_gt": res["num_gt"],
            "num_det": res["num_det"], "allpt": np.array(allpt), "bound": np.array(bound),
            "TP": np.array(tp), "FP": np.array(fp)}


def pycocotools_ap(frames: Sequence[Frame]) -> np.ndarray:
    """同一份数据喂给 COCOeval（bbox，areaRng all，maxDets 100），返回 10 个阈值上的 AP；没有真值时为 nan。

    注释 id 从 1 开始（pycocotools 用 0 表示"没配上"）；图像 id = 帧号 + 1，保证按帧顺序拼接。
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [{"id": k + 1, "width": 1280, "height": 720} for k in range(len(frames))]
    gt_anns, dt_anns = [], []
    for k, (g, d, s) in enumerate(frames):
        for x1, y1, x2, y2 in g:
            w, h = x2 - x1, y2 - y1
            gt_anns.append({"id": len(gt_anns) + 1, "image_id": k + 1, "category_id": 1,
                            "bbox": [x1, y1, w, h], "area": w * h, "iscrowd": 0})
        for (x1, y1, x2, y2), score in zip(d, s):
            dt_anns.append({"image_id": k + 1, "category_id": 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    T = len(M.COCO_IOU_THRS)
    if not gt_anns:
        return np.full(T, np.nan)
    if not dt_anns:
        return np.zeros(T)   # loadRes 不接受空列表；没有检测时 AP 就是 0
    with contextlib.redirect_stdout(io.StringIO()):   # pycocotools 往 stdout 打很多进度信息
        coco_gt = COCO()
        coco_gt.dataset = {"images": images, "annotations": gt_anns,
                           "categories": [{"id": 1, "name": CHECK_CLASS}]}
        coco_gt.createIndex()
        ev = COCOeval(coco_gt, coco_gt.loadRes(dt_anns), "bbox")
        ev.evaluate()
        ev.accumulate()
    p = ev.params
    q = ev.eval["precision"][:, :, 0, p.areaRngLbl.index("all"), p.maxDets.index(100)]   # (T, 101)
    return np.array([np.nan if np.all(row == -1) else row.mean() for row in q])


# --------------------------------------------------------------------------
# 诊断：可能让 eval_2d 的配对与 COCO 不同的情形
# --------------------------------------------------------------------------
def risk_counts(frames: Sequence[Frame], iou_thrs: np.ndarray = M.COCO_IOU_THRS) -> Dict[str, int]:
    """数三类"可能让配对不同"的情形（见模块说明第 2–4 条）：

    - near_thr：检测-真值对的 IoU 离某个阈值不到 NEAR_THR_TOL（float32 可能判反）；
    - iou_ties：同一个检测与两个以上真值的 IoU 完全相等且 ≥ 最低阈值（平局规则不同）；
    - max_det：单帧检测数的最大值（> 100 时 COCO 的 maxDets 上限才起作用）。
    """
    near = ties = max_det = 0
    for g, d, _ in frames:
        max_det = max(max_det, len(d))
        if len(g) == 0 or len(d) == 0:
            continue
        iou = M.box_iou(d, g)
        near += int(np.sum(np.min(np.abs(iou[..., None] - iou_thrs), axis=-1) < NEAR_THR_TOL))
        for row in iou:
            v = row[row >= iou_thrs.min()]
            ties += len(v) - len(np.unique(v))
    return {"near_thr": near, "iou_ties": ties, "max_det": max_det}


# --------------------------------------------------------------------------
# 读真实数据
# --------------------------------------------------------------------------
def load_video_frames(det_path: str, jobs: dict, min_score: float) -> Tuple[str, List[Frame]]:
    """一个检测文件 → (视频名, 每帧 (非忽略 vehicle 真值, vehicle 检测, 分数))。

    检测文件 ↔ job 的对应规则来自 evaluation/inputs.py，与 07_eval_labels.py 是同一份。
    """
    header, det_frames = read_detections(det_path)
    job = job_for_header(header, jobs, det_path)
    check_header_against_job(header, job, det_path)
    gt_frames = load_job_gt(job)
    frames: List[Frame] = []
    for k, gts in enumerate(gt_frames):
        g = frame_arrays(gts, CHECK_CLASS)
        det_boxes, det_scores = frame_det_arrays(det_frames[k], CHECK_CLASS, min_score=min_score)
        frames.append((g.boxes[~g.ignore], det_boxes, det_scores))
    return video_name(header), frames


def _fmt(v: float, width: int = 8) -> str:
    return f"{'nan':>{width}s}" if not np.isfinite(v) else f"{v:>{width}.4f}"


def _fmt_d(v: float, width: int = 10) -> str:
    return f"{'-':>{width}s}" if not np.isfinite(v) else f"{v:>+{width}.2e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", default="data/cosmos_jobs/smoke", help="Cosmos 任务包目录（含 <场景>__<变体>/job.json）")
    ap.add_argument("--dets", default="data/step7/detections", help="检测结果目录（*.jsonl）")
    ap.add_argument("--out", default="data/step7/legacy_check", help="导出与结果目录")
    ap.add_argument("--min-score", type=float, default=0.05, help="检测分数下限（默认 0.05，即推理时的下限）")
    args = ap.parse_args()

    jobs = load_jobs(args.jobs)
    det_paths = sorted(glob.glob(os.path.join(args.dets, "*.jsonl")))
    if not det_paths:
        raise SystemExit(f"{args.dets} 下没有 *.jsonl")
    os.makedirs(args.out, exist_ok=True)

    thrs = M.COCO_IOU_THRS
    i50, i75 = int(np.flatnonzero(np.isclose(thrs, 0.5))[0]), int(np.flatnonzero(np.isclose(thrs, 0.75))[0])
    rows = []          # crosscheck.csv
    printed = []       # 终端对照表
    for path in det_paths:
        name, frames = load_video_frames(path, jobs, args.min_score)
        root = os.path.join(args.out, name)
        gt_root, det_root = export_legacy_layout(root, frames)
        t0 = time.time()
        legacy = legacy_vehicle_stats(run_legacy(gt_root, det_root, os.path.join(root, "legacy_out")))
        t_legacy = time.time() - t0
        ours = ours_stats(frames)
        pyc = pycocotools_ap(frames)
        risk = risk_counts(frames)
        if not np.allclose(legacy["iou"], thrs):
            raise SystemExit(f"eval_2d 的阈值 {legacy['iou']} 与 COCO 的 {thrs} 对不上")
        n_gt, n_det = ours["num_gt"], sum(len(d) for _, d, _ in frames)
        print(f"{name}: 帧 {len(frames)}，vehicle 真值 {n_gt}（非忽略），检测 {n_det}（分数 ≥ {args.min_score}），"
              f"单帧最多 {risk['max_det']} 个；IoU 离阈值 < {NEAR_THR_TOL:g} 的配对 {risk['near_thr']} 个，"
              f"IoU 平局 {risk['iou_ties']} 处；eval_2d 用时 {t_legacy:.1f} s")
        for t, thr in enumerate(thrs):
            rows.append({
                "video": name, "iou": f"{thr:.2f}", "num_gt": n_gt, "num_det": n_det,
                "legacy": legacy["AP"][t], "ours": ours["AP_per_iou"][t], "pycocotools": pyc[t],
                "ours_allpt": ours["allpt"][t],
                "ours_minus_pycoco": ours["AP_per_iou"][t] - pyc[t],
                "legacy_minus_ours": legacy["AP"][t] - ours["AP_per_iou"][t],
                "legacy_minus_allpt": legacy["AP"][t] - ours["allpt"][t],
                "interp_bound": ours["bound"][t],
                "TP_legacy": int(legacy["TP"][t]), "TP_ours": int(ours["TP"][t]),
                "FP_legacy": int(legacy["FP"][t]), "FP_ours": int(ours["FP"][t]),
            })
        # 终端只打 0.50、0.75 和 0.50:0.95 平均（eval_2d 的 "mAP" 就是 vehicle 10 个阈值的平均）
        for label, sel in (("0.50", [i50]), ("0.75", [i75]), ("0.50:0.95", list(range(len(thrs))))):
            vals = {k: float(np.mean(v[sel])) for k, v in
                    (("legacy", legacy["AP"]), ("ours", ours["AP_per_iou"]), ("pyc", pyc), ("allpt", ours["allpt"]))}
            tp_same = bool(np.all(legacy["TP"][sel] == ours["TP"][sel]) and np.all(legacy["FP"][sel] == ours["FP"][sel]))
            printed.append((name, label, vals, tp_same))

    csv_path = os.path.join(args.out, "crosscheck.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})

    print()
    print(f"三方 AP 对照（vehicle；person 不在 eval_2d 的类别表里，无法校验）")
    head = (f"{'video':42s} {'IoU':>9s} {'legacy':>8s} {'ours':>8s} {'pycoco':>8s} {'ours_allpt':>10s} "
            f"{'ours-pyc':>10s} {'legacy-ours':>11s} {'legacy-allpt':>12s} {'TP/FP同':>6s}")
    print(head)
    print("-" * len(head))
    for name, label, v, tp_same in printed:
        if not np.isfinite(v["ours"]):
            print(f"{name:42s} {label:>9s}   没有 vehicle 真值：eval_2d 记 AP=None（mAP 0.0），我们 nan，pycocotools −1，不比较")
            continue
        print(f"{name:42s} {label:>9s} {_fmt(v['legacy'])} {_fmt(v['ours'])} {_fmt(v['pyc'])} {_fmt(v['allpt'], 10)} "
              f"{_fmt_d(v['ours'] - v['pyc'])} {_fmt_d(v['legacy'] - v['ours'], 11)} "
              f"{_fmt_d(v['legacy'] - v['allpt'], 12)} {'是' if tp_same else '否':>6s}")

    valid = [r for r in rows if np.isfinite(r["ours"])]
    if valid:
        def mx(key):
            return max(abs(r[key]) for r in valid)
        print()
        print(f"逐阈值最大 |差|（{len(valid)} 个 视频×阈值）：ours−pycocotools {mx('ours_minus_pycoco'):.2e}；"
              f"legacy−ours {mx('legacy_minus_ours'):.2e}（插值差异，上界 0.01）；"
              f"legacy−ours_allpt {mx('legacy_minus_allpt'):.2e}（float32 噪声，应 ≲ 1e-6）")
        # 逐行核对：插值差异不超过该行自己的上界 (p(0) − p(1))/100（留 1e-6 给 float32 噪声）
        over = [r for r in valid if abs(r["legacy_minus_ours"]) > r["interp_bound"] + 1e-6]
        print(f"|legacy − ours| ≤ 该行上界 (p(0) − p(1))/100：{len(valid) - len(over)}/{len(valid)} 行满足"
              + ("" if not over else f"；超出的行：{[(r['video'], r['iou']) for r in over]}"))
        same = all(r["TP_legacy"] == r["TP_ours"] and r["FP_legacy"] == r["FP_ours"] for r in valid)
        print(f"TP / FP 计数在所有视频、所有阈值上{'完全相同：配对一致，legacy 与 ours 的差别只来自插值方式' if same else '有不同，见 crosscheck.csv'}")
    print(f"明细：{os.path.abspath(csv_path)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as e:
        # 与原先借用 07_eval_labels.py 时（那边抛 SystemExit）的表现一致：打印一行原因退出
        sys.exit(f"错误：{e}")
