#!/usr/bin/env python3
"""把一段采集导出成控制视频目录（rgb / depth / semantic / instance / edge [/ blur] 的 mp4 + manifest.json），
导出后默认运行压缩损失检查和帧对齐检查，并打印摘要。不需要 CARLA 服务器。

用法：
    python scripts/05_export_controls.py data/seq/clear_a --num-frames 93
    python scripts/05_export_controls.py data/scn/final/cut_in_0000 --out data/controls/cut_in_0000 --fps 16
    python scripts/05_export_controls.py data/seq/clear_a --num-frames 93 --crf-sweep 0:yuv444p,0,12,18,23 \
        --out data/controls/_crf_sweep

视频第 k 帧 = 数据帧 start + k·stride。--fps 只改写进文件的播放帧率，不增删帧。
检查结果写到 <out>/check.json。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from conditioning.check import check_alignment, check_export, crf_sweep
from conditioning.controls import OFFICIAL_CANNY_TAGS
from conditioning.export import ALL_CONTROLS, DEFAULT_CONTROLS, ControlParams, export_sequence
from conditioning.video import DEFAULT_CRF, DEFAULT_PIX_FMT, DEFAULT_PRESET


def _size(text: str):
    w, h = text.lower().split("x")
    return int(w), int(h)


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def print_summary(res, align=None) -> None:
    print(f"检查了 {res['frames_checked']} 帧（步长 {res['frame_step']}）")
    for n in ("rgb", "depth", "semantic", "instance", "edge", "blur"):
        if n in res:
            print(f"  {n:9s} {res[n]['bytes'] / 1e6:7.2f} MB  MAE {res[n]['mae']:.3f}  PSNR {res[n]['psnr_db']:.2f} dB")
    if "semantic" in res:
        r = res["semantic"]
        print(f"  语义：像素正确率 {r['pixel_acc']:.4f}（内部 {r['inner_acc']:.5f}，边界 {r['border_acc']:.4f}，"
              f"边界像素占 {r['border_share']:.3f}）")
        print("        按类别：" + "  ".join(f"{k} {v:.3f}" for k, v in r["per_class_acc"].items()))
    if "instance" in res:
        r = res["instance"]
        print(f"  实例：前景像素还原正确率 {r['fg_pixel_acc']:.4f}；{r['objects']} 个目标·帧，"
              f"召回均值 {_fmt(r['object_recall_mean'])}、最小 {_fmt(r['object_recall_min'])}，"
              f"小目标（<{r['small_threshold_px']} px）{r['small_objects']} 个、均值 {_fmt(r['small_object_recall_mean'])}，"
              f"其余 {r['large_objects']} 个、均值 {_fmt(r['large_object_recall_mean'])}、最小 {_fmt(r['large_object_recall_min'])}；"
              f"背景误判为目标 {r['bg_false_track_rate']:.2e}")
    if "edge" in res:
        r = res["edge"]
        print(f"  边缘：精确率 {r['precision']:.4f}  召回率 {r['recall']:.4f}")
    if "depth" in res:
        print("  深度相对误差中位数 / p95（括号里是不压缩、只有 8 位量化的下限）：")
        for b in res["depth"]["bins"]:
            if b["px"]:
                lo, hi = b["range_m"]
                print(f"        {lo:5g}–{hi:<5g} m  {b['rel_err_median']:.4f} / {b['rel_err_p95']:.4f}"
                      f"   ({b['quant_only_median']:.4f} / {b['quant_only_p95']:.4f})  {b['px']} px")
    if align is not None:
        print(f"  对齐：instance 像素落在 bbox_visible 内的比例 {align['aligned_inside_ratio']:.4f}；"
              f"错开 {align['offset']} 帧的对照 {align['shifted_inside_ratio']:.4f}")
        print(f"        解码像素紧框与 bbox_visible 的 IoU 均值 {align['aligned_box_iou']:.4f}；"
              f"错开 {align['offset']} 帧的对照 {align['shifted_box_iou']:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="sequence 目录（含 meta.json）")
    ap.add_argument("--out", help="输出目录，默认 data/controls/<src 的目录名>")
    ap.add_argument("--start", type=int, default=0, help="起始数据帧号")
    ap.add_argument("--num-frames", type=int, default=None, help="导出帧数，默认到数据末尾")
    ap.add_argument("--stride", type=int, default=1, help="数据帧步长（默认 1，即不跳帧）")
    ap.add_argument("--fps", type=float, default=None, help="写进视频的帧率，默认 = 数据帧率（1/fixed_delta_s）")
    ap.add_argument("--crf", type=int, default=DEFAULT_CRF, help=f"x264 质量，0 = 无损（默认 {DEFAULT_CRF}）")
    ap.add_argument("--preset", default=DEFAULT_PRESET)
    ap.add_argument("--pix-fmt", default=DEFAULT_PIX_FMT)
    ap.add_argument("--size", type=_size, default=None, help="输出分辨率 WxH，默认不缩放")
    ap.add_argument("--controls", nargs="+", default=list(DEFAULT_CONTROLS), choices=ALL_CONTROLS)
    ap.add_argument("--edge-tags", type=int, nargs="+", default=list(OFFICIAL_CANNY_TAGS),
                    help="边缘控制保留的语义标签（默认与官方 canny_classes 实际生效的一致）")
    ap.add_argument("--no-check", action="store_true", help="导出后不做检查")
    ap.add_argument("--check-step", type=int, default=1, help="压缩检查每隔几帧查一帧")
    ap.add_argument("--crf-sweep", default=None,
                    help="编码设置扫描，逗号分隔，每项 crf 或 crf:pix_fmt，例如 0:yuv444p,0,12,18,23")
    args = ap.parse_args()

    out = args.out or os.path.join("data", "controls", os.path.basename(os.path.normpath(args.src)))
    params = ControlParams(edge_keep_tags=tuple(args.edge_tags))
    common = dict(start=args.start, num_frames=args.num_frames, stride=args.stride, fps=args.fps,
                  preset=args.preset, size=args.size, controls=args.controls, params=params)

    if args.crf_sweep:
        settings = []
        for item in args.crf_sweep.split(","):
            crf, _, pix = item.partition(":")
            settings.append({"crf": int(crf), "pix_fmt": pix or args.pix_fmt})
        t0 = time.time()
        rows = crf_sweep(args.src, out, settings, frame_step=args.check_step, **common)
        print(f"扫描 {len(rows)} 个设置，用时 {time.time() - t0:.0f} 秒")
        keys = list(rows[0]["summary"].keys())
        print("| 指标 | " + " | ".join(r["setting"] for r in rows) + " |")
        print("|---|" + "---|" * len(rows))
        for k in keys:
            print(f"| {k} | " + " | ".join(_fmt(r["summary"].get(k)) for r in rows) + " |")
        with open(os.path.join(out, "crf_sweep.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        return 0

    t0 = time.time()
    man = export_sequence(args.src, out, crf=args.crf, pix_fmt=args.pix_fmt, progress=True, **common)
    print(f"导出 {man['frames']['count']} 帧到 {out}，{man['video']['width']}×{man['video']['height']}，"
          f"{man['video']['fps']:g} fps，用时 {time.time() - t0:.0f} 秒")
    if args.no_check:
        return 0
    t0 = time.time()
    res = check_export(out, frame_step=args.check_step)
    align = check_alignment(out) if "instance" in man["controls"] else None
    with open(os.path.join(out, "check.json"), "w", encoding="utf-8") as f:
        json.dump({"compression": res, "alignment": align}, f, ensure_ascii=False, indent=1)
    print(f"检查用时 {time.time() - t0:.0f} 秒")
    print_summary(res, align)
    return 0


if __name__ == "__main__":
    sys.exit(main())
