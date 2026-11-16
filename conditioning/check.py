"""导出结果的检查：压缩损失 + 帧对齐。

H.264 是有损压缩，而控制视频里的"颜色"是有含义的：语义图的颜色代表类别，实例图的颜色代表哪一个目标，
深度图的灰度代表距离。所以不能只看"画面像不像"，要把视频解码回来，按每种控制的含义还原成数值，再与真值比较：

| 控制     | 指标 |
|----------|------|
| 全部     | 与编码前的图相比的平均绝对差 MAE（0–255）和 PSNR（dB） |
| semantic | 按最近调色板颜色还原类别后的像素正确率；按类别的正确率；类别边界处 vs 内部的正确率 |
| instance | 每个目标的像素能否还原回正确的 track（逐目标召回率）；背景被误判为某个目标的比例 |
| edge     | 二值化（> 127）后相对编码前边缘图的精确率、召回率 |
| depth    | 还原回米后的相对误差，按距离分段；同时给出"不压缩、只有 8 位量化"的误差作为下限 |

"编码前的图"不存盘，而是按 manifest 里记录的参数从源数据重新算一遍——控制的计算是确定性的，
这同时检查了 manifest 是否完整到足以复现导出。

对齐检查（check_alignment）：从 instance.mp4 解码某帧，把每个目标的像素与该帧 labels 的 bbox_visible 比较，
落在框内的比例应接近 1；作为对照，再用错开几帧的 labels 算一次，比例应明显下降。这证明视频帧与真值没有错位。
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from capture.dataset import SequenceReader

from . import controls as C
from .export import ControlParams, compute_controls, load_manifest
from .video import read_video

# 深度误差的距离分段（米）。天空（CARLA 里 ≥ 999 米）单独排除：它不是真实距离
DEPTH_BINS_M = (0.0, 5.0, 10.0, 20.0, 50.0, 100.0, 999.0)
SMALL_OBJECT_PX = 400   # "小目标"：可见像素少于这个数（约 20×20），压缩边界效应对它们影响最大


def _psnr(mse: float) -> float:
    return float("inf") if mse == 0 else float(10.0 * np.log10(255.0 ** 2 / mse))


class _Acc:
    """简单的累加器：分子分母分开累加，最后再除，避免"平均的平均"。"""

    def __init__(self, n: int = 1):
        self.num = np.zeros(n, dtype=np.float64)
        self.den = np.zeros(n, dtype=np.float64)

    def add(self, num, den) -> None:
        self.num += num
        self.den += den

    def ratio(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.num / self.den


def _reference(reader: SequenceReader, data_frame: int, params: ControlParams, which: Sequence[str],
               size_wh) -> Dict[str, Any]:
    """按 manifest 的参数重算某一帧的编码前控制图，并返回缩放后的源数据（用于还原后的比较）。"""
    frame = reader.load_frame(data_frame)
    track = reader.track_id_image(frame)
    imgs = compute_controls(frame.rgb, frame.depth_m, frame.semantic, track, params, which, size_wh)
    _, depth_m, tags, track = C.resize_sources(frame.rgb, frame.depth_m, frame.semantic, track, size_wh)
    return {"imgs": imgs, "depth_m": depth_m, "tags": tags, "track": track, "record": frame.record}


def check_export(out_dir: str, max_frames: Optional[int] = None, frame_step: int = 1) -> Dict[str, Any]:
    """逐帧比较导出的视频与编码前的控制图。frame_step > 1 时只检查每隔 frame_step 帧的一帧（省时间）。

    返回结构化结果（可直接 json.dump），键是控制名。
    """
    man = load_manifest(out_dir)
    reader = SequenceReader(man["source"]["path"])
    params = ControlParams.from_dict(man["control_params"])
    which = list(man["controls"].keys())
    size_wh = (man["video"]["width"], man["video"]["height"]) if man["video"]["resized"] else None
    fmap = man["frames"]["map"]
    ks = list(range(0, len(fmap), frame_step))
    if max_frames is not None:
        ks = ks[:max_frames]

    decoders = {name: read_video(os.path.join(out_dir, man["controls"][name]["file"]), ks) for name in which}
    mse = {n: [] for n in which}
    mae = {n: [] for n in which}
    sem_cls = _Acc(C.NUM_TAGS)
    sem_all, sem_inner, sem_border = _Acc(), _Acc(), _Acc()
    inst_px, inst_bg = _Acc(), _Acc()
    inst_objects: List[Dict[str, Any]] = []
    edge_tp = edge_fp = edge_fn = 0
    nb = len(DEPTH_BINS_M) - 1
    depth_err: List[List[np.ndarray]] = [[] for _ in range(nb)]
    depth_err_q: List[List[np.ndarray]] = [[] for _ in range(nb)]

    for k in ks:
        ref = _reference(reader, fmap[k]["data_frame"], params, which, size_wh)
        for name in which:
            dec = next(decoders[name]).astype(np.int16)
            want = ref["imgs"][name]
            if want.ndim == 2:
                want = np.repeat(want[..., None], 3, axis=2)
            diff = dec - want.astype(np.int16)
            mse[name].append(float((diff.astype(np.float64) ** 2).mean()))
            mae[name].append(float(np.abs(diff).mean()))
            dec = dec.astype(np.uint8)

            if name == "semantic":
                tags = ref["tags"].copy()
                tags[tags >= C.NUM_TAGS] = 0              # 未知标签编码成黑色，等同 Unlabeled
                got = C.semantic_from_control(dec)
                ok = got == tags
                sem_all.add(ok.sum(), ok.size)
                sem_cls.add(np.bincount(tags[ok], minlength=C.NUM_TAGS)[:C.NUM_TAGS],
                            np.bincount(tags.ravel(), minlength=C.NUM_TAGS)[:C.NUM_TAGS])
                # 类别边界：3×3 邻域里出现不止一种类别的像素。yuv420p 的色度在 2×2 块内共享，误差应集中在这里
                kernel = np.ones((3, 3), np.uint8)
                border = cv2.dilate(tags, kernel) != cv2.erode(tags, kernel)
                sem_border.add(ok[border].sum(), border.sum())
                sem_inner.add(ok[~border].sum(), (~border).sum())

            elif name == "instance":
                track = ref["track"]
                # 候选只取本帧"可见"的目标（labels 的 visible_px > 0），这是解码生成视频时同样能拿到的信息。
                # 随机交通里 labels 含 80 个左右的目标，全部当候选时色相间隔只有几度，边界像素容易被判给别的目标
                cands = {int(l["track_id"]) for l in ref["record"]["labels"] if l.get("visible_px")}
                cands |= set(np.unique(track[track >= 0]).tolist())
                got = C.instance_from_control(dec, sorted(cands))
                fg = track >= 0
                inst_px.add((got[fg] == track[fg]).sum(), fg.sum())
                inst_bg.add((got[~fg] >= 0).sum(), (~fg).sum())
                for t in np.unique(track[fg]):
                    m = track == t
                    n_px = int(m.sum())
                    inst_objects.append({"k": k, "track_id": int(t), "px": n_px,
                                         "recall": float((got[m] == t).sum() / n_px)})

            elif name == "edge":
                e_ref = want[..., 0] > 127
                e_dec = dec.mean(axis=2) > 127
                edge_tp += int((e_ref & e_dec).sum())
                edge_fp += int((~e_ref & e_dec).sum())
                edge_fn += int((e_ref & ~e_dec).sum())

            elif name == "depth":
                d = ref["depth_m"]
                gray_dec = np.round(dec.astype(np.float32).mean(axis=2)).astype(np.uint8)
                d_dec = C.depth_from_control(gray_dec, params.depth_near_m, params.depth_far_m)
                d_q = C.depth_from_control(ref["imgs"]["depth"], params.depth_near_m, params.depth_far_m)
                rel = np.abs(d_dec - d) / d
                rel_q = np.abs(d_q - d) / d
                for b in range(nb):
                    m = (d >= DEPTH_BINS_M[b]) & (d < DEPTH_BINS_M[b + 1])
                    depth_err[b].append(rel[m])
                    depth_err_q[b].append(rel_q[m])

    result: Dict[str, Any] = {"frames_checked": len(ks), "frame_step": frame_step}
    for name in which:
        result[name] = {"mae": float(np.mean(mae[name])), "psnr_db": _psnr(float(np.mean(mse[name]))),
                        "psnr_db_worst_frame": _psnr(float(np.max(mse[name]))),
                        "bytes": man["controls"][name]["bytes"]}
    if "semantic" in which:
        per = sem_cls.ratio()
        result["semantic"].update({
            "pixel_acc": float(sem_all.ratio()[0]),
            "inner_acc": float(sem_inner.ratio()[0]),
            "border_acc": float(sem_border.ratio()[0]),
            "border_share": float(sem_border.den[0] / max(1.0, sem_all.den[0])),
            "per_class_acc": {C_name(t): float(per[t]) for t in range(C.NUM_TAGS) if sem_cls.den[t] > 0},
            "per_class_px": {C_name(t): int(sem_cls.den[t]) for t in range(C.NUM_TAGS) if sem_cls.den[t] > 0},
        })
    if "instance" in which:
        rec = np.array([o["recall"] for o in inst_objects]) if inst_objects else np.zeros(0)
        small = np.array([o["recall"] for o in inst_objects if o["px"] < SMALL_OBJECT_PX])
        result["instance"].update({
            "fg_pixel_acc": float(inst_px.ratio()[0]),
            "bg_false_track_rate": float(inst_bg.ratio()[0]),
            "objects": len(inst_objects),
            "object_recall_mean": float(rec.mean()) if rec.size else None,
            "object_recall_min": float(rec.min()) if rec.size else None,
            "objects_recall_ge_0_9": float((rec >= 0.9).mean()) if rec.size else None,
            "small_objects": int(small.size),
            "small_object_recall_mean": float(small.mean()) if small.size else None,
            "small_threshold_px": SMALL_OBJECT_PX,
            "large_objects": int(rec.size - small.size),
            "large_object_recall_mean": float(rec[np.array([o["px"] >= SMALL_OBJECT_PX for o in inst_objects])].mean())
            if rec.size > small.size else None,
            "large_object_recall_min": float(rec[np.array([o["px"] >= SMALL_OBJECT_PX for o in inst_objects])].min())
            if rec.size > small.size else None,
        })
    if "edge" in which:
        p = edge_tp / max(1, edge_tp + edge_fp)
        r = edge_tp / max(1, edge_tp + edge_fn)
        result["edge"].update({"precision": p, "recall": r, "f1": 2 * p * r / max(1e-12, p + r),
                               "ref_edge_px": edge_tp + edge_fn})
    if "depth" in which:
        bins = []
        for b in range(nb):
            e = np.concatenate(depth_err[b]) if depth_err[b] else np.zeros(0)
            q = np.concatenate(depth_err_q[b]) if depth_err_q[b] else np.zeros(0)
            bins.append({"range_m": [DEPTH_BINS_M[b], DEPTH_BINS_M[b + 1]], "px": int(e.size),
                         "rel_err_median": float(np.median(e)) if e.size else None,
                         "rel_err_p95": float(np.percentile(e, 95)) if e.size else None,
                         "quant_only_median": float(np.median(q)) if q.size else None,
                         "quant_only_p95": float(np.percentile(q, 95)) if q.size else None})
        result["depth"]["bins"] = bins
    return result


def C_name(tag: int) -> str:
    from capture.classes import TAG_NAMES
    return TAG_NAMES.get(tag, str(tag))


def check_alignment(out_dir: str, num_frames: int = 5, min_px: int = 50, offset: int = 5) -> Dict[str, Any]:
    """对齐检查：instance.mp4 第 k 帧里每个 track 的像素，落在数据帧 labels 的 bbox_visible 内的比例。

    - 选 num_frames 个均匀分布的视频帧；只统计可见像素 ≥ min_px 的目标（太小的目标，几像素的压缩误差就能改变比例）。
    - inside_ratio：按像素加权的"框内比例"，正确对齐时应接近 1（不到 1 来自压缩在目标边界造成的误判）。
    - 对照组：用错开 offset 帧（视频帧 k ↔ 数据帧 map[k+offset]）的 labels 再算一次；目标在动，比例应明显下降。
      如果两者差不多，说明这段画面几乎静止，检查不出错位，需要换帧或加大 offset。
    缩放导出时，bbox 按输出分辨率等比缩放。
    """
    man = load_manifest(out_dir)
    if "instance" not in man["controls"]:
        raise ValueError("没有导出 instance.mp4，无法做对齐检查")
    reader = SequenceReader(man["source"]["path"])
    fmap = man["frames"]["map"]
    n = len(fmap)
    ks = sorted(set(np.linspace(0, max(0, n - 1 - offset), num_frames).round().astype(int).tolist()))
    sx = man["video"]["width"] / man["video"]["source_size"][0]
    sy = man["video"]["height"] / man["video"]["source_size"][1]
    frames = dict(zip(ks, read_video(os.path.join(out_dir, man["controls"]["instance"]["file"]), ks)))

    def score(labels, got) -> Dict[str, float]:
        inside = total = objs = 0
        ious: List[float] = []
        for lab in labels:
            if not lab.get("visible_px") or lab["visible_px"] < min_px or lab.get("bbox_visible") is None:
                continue
            m = got == int(lab["track_id"])
            n_px = int(m.sum())
            if n_px == 0:
                continue
            x1, y1, x2, y2 = lab["bbox_visible"]
            vs, us = np.nonzero(m)
            # 像素 (u, v) 的中心是 (u+0.5, v+0.5)；bbox_visible 是 [x1, x2) × [y1, y2) 的像素角点坐标
            uc, vc = (us + 0.5), (vs + 0.5)
            ok = (uc >= x1 * sx) & (uc <= x2 * sx) & (vc >= y1 * sy) & (vc <= y2 * sy)
            inside += int(ok.sum())
            total += n_px
            objs += 1
            # 更严格的指标：解码出的像素的紧框 与 bbox_visible 的 IoU。"框内比例"对慢速运动不敏感
            # （错开几帧，旧框仍大致包住新像素），IoU 对一两像素的平移就有反应。
            # 紧框之前先做 3×3 开运算：yuv420p 在相邻两车交界处产生的中间色，会让几十个零散像素被判给
            # 颜色相近的另一个 track（实测 clear_a 第 0 帧 track 20 的 75 个边界像素判给了 track 15），
            # 零散像素会把紧框拉得很大。开运算去掉这些细碎像素；目标太细、开运算后为空时退回原掩码。
            opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
            bv, bu = np.nonzero(opened if opened.any() else m)
            bx1, by1, bx2, by2 = bu.min(), bv.min(), bu.max() + 1, bv.max() + 1
            ix = max(0.0, min(bx2, x2 * sx) - max(bx1, x1 * sx))
            iy = max(0.0, min(by2, y2 * sy) - max(by1, y1 * sy))
            inter = ix * iy
            union = (bx2 - bx1) * (by2 - by1) + (x2 - x1) * sx * (y2 - y1) * sy - inter
            ious.append(inter / union if union > 0 else 0.0)
        return {"objects": objs, "pixels": total, "inside_ratio": inside / total if total else float("nan"),
                "box_iou_mean": float(np.mean(ious)) if ious else float("nan"),
                "box_iou_min": float(np.min(ious)) if ious else float("nan")}

    rows = []
    for k in ks:
        rec = reader.load_record(fmap[k]["data_frame"])
        rec_off = reader.load_record(fmap[k + offset]["data_frame"])
        # 候选只取可见目标（同 check_export）；把错开帧的可见目标也加入，让对照组公平
        cands = {int(l["track_id"]) for l in rec["labels"] + rec_off["labels"] if l.get("visible_px")}
        got = C.instance_from_control(frames[k], sorted(cands))
        rows.append({"video_frame": k, "data_frame": fmap[k]["data_frame"],
                     "aligned": score(rec["labels"], got), "shifted": score(rec_off["labels"], got)})

    def pooled(key):
        px = sum(r[key]["pixels"] for r in rows)
        ins = sum(r[key]["inside_ratio"] * r[key]["pixels"] for r in rows if r[key]["pixels"])
        return ins / px if px else float("nan")

    def mean_iou(key):
        vals = [r[key]["box_iou_mean"] for r in rows if r[key]["objects"]]
        return float(np.mean(vals)) if vals else float("nan")

    return {"frames": rows, "offset": offset, "min_px": min_px,
            "aligned_inside_ratio": pooled("aligned"), "shifted_inside_ratio": pooled("shifted"),
            "aligned_box_iou": mean_iou("aligned"), "shifted_box_iou": mean_iou("shifted")}


# ---------------------------------------------------------------------------
# 编码质量扫描与摘要
# ---------------------------------------------------------------------------

def summarize(result: Dict[str, Any]) -> Dict[str, Any]:
    """把 check_export 的结果压成一行便于比较的数字（用于打印表格）。"""
    row: Dict[str, Any] = {}
    names = [n for n in ("rgb", "depth", "semantic", "instance", "edge", "blur") if n in result]
    row["total_MB"] = sum(result[n]["bytes"] for n in names) / 1e6
    for n in names:
        row[f"{n}_MB"] = result[n]["bytes"] / 1e6
        row[f"{n}_psnr"] = result[n]["psnr_db"]
    if "semantic" in result:
        s = result["semantic"]
        row.update(sem_acc=s["pixel_acc"], sem_inner=s["inner_acc"], sem_border=s["border_acc"],
                   sem_ped=s["per_class_acc"].get("Pedestrians"), sem_car=s["per_class_acc"].get("Car"),
                   sem_pole=s["per_class_acc"].get("Poles"), sem_tsign=s["per_class_acc"].get("TrafficSigns"))
    if "instance" in result:
        i = result["instance"]
        row.update(inst_acc=i["fg_pixel_acc"], inst_min=i["object_recall_min"],
                   inst_small=i["small_object_recall_mean"], inst_bg_fp=i["bg_false_track_rate"])
    if "edge" in result:
        row.update(edge_p=result["edge"]["precision"], edge_r=result["edge"]["recall"])
    if "depth" in result:
        for b in result["depth"]["bins"]:
            lo, hi = b["range_m"]
            row[f"depth_med_{lo:g}-{hi:g}m"] = b["rel_err_median"]
    return row


def crf_sweep(src: str, out_root: str, settings: Sequence[Dict[str, Any]], frame_step: int = 1,
              **export_kwargs) -> List[Dict[str, Any]]:
    """对同一段数据用不同的编码设置各导出一次并检查。settings 例如 [{"crf": 0, "pix_fmt": "yuv444p"}, {"crf": 12}, …]。

    每个设置导出到 out_root/<crf>_<pix_fmt>/，返回每个设置的摘要行（含完整检查结果）。
    """
    from .export import export_sequence
    rows = []
    for s in settings:
        tag = f"crf{s['crf']}_{s.get('pix_fmt', 'yuv420p')}"
        out = os.path.join(out_root, tag)
        export_sequence(src, out, write_templates=False, **dict(export_kwargs, **s))
        res = check_export(out, frame_step=frame_step)
        rows.append({"setting": tag, **s, "summary": summarize(res), "result": res})
    return rows
