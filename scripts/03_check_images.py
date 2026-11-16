#!/usr/bin/env python3
"""扫描已有数据的 RGB，找出疑似渲染损坏的帧（检测量与阈值见 capture/quality.py）。

用法：
    python scripts/03_check_images.py data/seq/clear_a
    python scripts/03_check_images.py data/scn/e2e/* data/scn_dev/regress_clear_noon_3s

每段输出：帧数、最大品红像素比例、最大相邻帧差、疑似损坏的帧号区间。
检测是从磁盘上的 PNG 重新算的，不依赖 meta.json 里的统计（旧数据没有这项统计）。
有任何一段疑似损坏时，退出码为 1，方便在脚本里使用。
"""
from __future__ import annotations

import argparse
import os
import sys

from capture.dataset import SequenceReader
from capture.quality import FRAME_JUMP_THRESHOLD, MAGENTA_SHARE_THRESHOLD, QualityTracker, check_frame


def scan(root: str):
    reader = SequenceReader(root)
    tracker = QualityTracker()
    reasons = {}
    previous = None
    for index in reader.indices:
        rgb = reader.load_raw("rgb", index)
        result = check_frame(rgb, previous)
        tracker.add(index, result)
        if result["suspect"]:
            reasons[index] = result["reasons"]
        previous = rgb
    return len(reader), tracker.summary(), reasons


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", help="一个或多个数据目录（不是数据目录的路径会被跳过）")
    args = ap.parse_args()

    print(f"阈值：品红像素比例 > {100 * MAGENTA_SHARE_THRESHOLD:.0f}%，或相邻帧平均差 > {FRAME_JUMP_THRESHOLD:.0f}")
    any_bad = False
    for root in args.roots:
        if not os.path.isfile(os.path.join(root, "meta.json")):
            continue
        n, s, reasons = scan(root)
        bad = s["corrupted_frames"]
        any_bad |= bool(bad)
        line = (f"{root}: {n} 帧｜最大品红 {100 * s['max_corruption_share']:.2f}%｜"
                f"最大相邻帧差 {s['max_frame_jump']:.1f}｜")
        if bad:
            only_jump = [i for i in bad if reasons[i] == ["frame_jump"]]
            line += f"疑似损坏 {len(bad)} 帧，区间 {s['corrupted_ranges']}"
            if only_jump:
                line += f"（其中仅因帧间突变：{only_jump}）"
        else:
            line += "未发现异常"
        print(line)
    return 1 if any_bad else 0


if __name__ == "__main__":
    sys.exit(main())
