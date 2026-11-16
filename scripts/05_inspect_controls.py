#!/usr/bin/env python3
"""把导出的控制视频拼成一张对照图，用来肉眼检查。

用法：
    python scripts/05_inspect_controls.py data/controls/clear_a
    python scripts/05_inspect_controls.py data/controls/clear_a --frames 0 46 92 --out /tmp/a.png

每行是一个视频帧，各列依次是 rgb / depth / semantic / instance / edge（有 blur.mp4 时再加一列）。
所有图都是从 mp4 解码出来的，不读源数据：这张图同时验证了视频文件本身（能解码、帧数对、各控制之间对齐）。
左上角标出"视频帧 k ↔ 数据帧 n、仿真时间"，来自 manifest.json。
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

from conditioning.export import load_manifest
from conditioning.video import read_video

ORDER = ("rgb", "depth", "semantic", "instance", "edge", "blur")


def _label(img: np.ndarray, text: str, row: int = 0) -> None:
    for color, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):   # 黑边白字，在任何背景上都看得清
        cv2.putText(img, text, (8, 22 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, thick, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="控制目录（含 manifest.json）")
    ap.add_argument("--frames", type=int, nargs="+", default=None, help="视频帧号，默认首、中、尾三帧")
    ap.add_argument("--tile-width", type=int, default=480)
    ap.add_argument("--out", default=None, help="输出 PNG，默认 <dir>/inspect.png")
    args = ap.parse_args()

    man = load_manifest(args.dir)
    n = man["frames"]["count"]
    ks = args.frames if args.frames is not None else sorted({0, n // 2, n - 1})
    if any(k < 0 or k >= n for k in ks):
        raise SystemExit(f"视频帧号要在 0–{n - 1} 之间")
    names = [c for c in ORDER if c in man["controls"]]
    w, h = man["video"]["width"], man["video"]["height"]
    tw = args.tile_width
    th = int(round(h * tw / w))

    decoded = {c: dict(zip(sorted(ks), read_video(os.path.join(args.dir, man["controls"][c]["file"]), ks)))
               for c in names}
    rows = []
    for k in ks:
        tiles = []
        for c in names:
            tile = cv2.resize(decoded[c][k], (tw, th), interpolation=cv2.INTER_AREA if c == "rgb" else cv2.INTER_NEAREST)
            tile = np.ascontiguousarray(tile)
            _label(tile, c)
            if c == "rgb":
                m = man["frames"]["map"][k]
                _label(tile, f"video {k} <-> data {m['data_frame']}  t={m['time_s']:.2f}s", 1)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    sheet = np.vstack(rows)
    out = args.out or os.path.join(args.dir, "inspect.png")
    cv2.imwrite(out, sheet)
    print(f"写入 {out}（{len(ks)} 行 × {len(names)} 列，{sheet.shape[1]}×{sheet.shape[0]}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
