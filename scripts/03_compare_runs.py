#!/usr/bin/env python3
"""比较两段采集，回答"可复现到什么程度"。

用法：
    python scripts/03_compare_runs.py data/step3/clear_a data/step3/clear_b
    python scripts/03_compare_runs.py data/step3/clear_a data/step3/rain --json out.json

分两层报告（计算在 capture/compare.py 里）：
    状态层：自车和每个目标的位置是否相同
    图像层：RGB、深度、实例分割的像素差异

两种典型用法：
    同配置跑两次        → 检查采集是否可复现
    同种子、不同天气    → 检查"交通相同、只有外观不同"是否成立（状态层应当一致，RGB 应当明显不同）
"""
from __future__ import annotations

import argparse
import json

from capture.compare import compare_sequences
from capture.dataset import SequenceReader


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--max-frames", type=int, default=None, help="只比较前若干帧")
    ap.add_argument("--json", default="", help="把完整结果写到这个 JSON 文件")
    args = ap.parse_args()

    a, b = SequenceReader(args.a), SequenceReader(args.b)
    result = compare_sequences(a, b, args.max_frames)
    state, images = result["state"], result["images"]

    print(f"A: {args.a}（天气 {a.meta['config']['weather']['preset']}，种子 {a.meta['config']['seed']}）")
    print(f"B: {args.b}（天气 {b.meta['config']['weather']['preset']}，种子 {b.meta['config']['seed']}）")
    print(f"比较了 {result['frames_compared']} 帧\n")

    print("状态层")
    print(f"  自车位置最大差      {state['max_ego_position_diff_m']:.6f} m")
    print(f"  目标中心最大差      {state['max_object_center_diff_m']:.6f} m（共配对 {state['object_pairs_compared']} 次）")
    print(f"  每帧的目标集合相同  {'是' if state['same_objects_every_frame'] else '否'}")
    print(f"  每帧的场景状态相同  {'是' if state['same_scenario_status_every_frame'] else '否'}")
    print(f"  结论                {'一致' if state['identical'] else '不一致'}\n")

    print("真值")
    print(f"  同一目标的可见像素数最大相差 {result['labels']['max_visible_px_diff']} 个像素\n")

    print("图像层（各帧平均）")
    rgb, depth = images["rgb"], images["depth"]
    print(f"  RGB       平均绝对差 {rgb['mean_abs_diff']:.3f} / 255｜差值超过 2 的像素 {100 * rgb['share_over_threshold']:.2f}%"
          f"｜完全相同的像素 {100 * rgb['share_identical']:.2f}%")
    print(f"  深度      相差超过 {100 * depth['tolerance_m']:.0f} 厘米的像素 {100 * depth['share_different']:.2f}%")
    if depth["different_pixels_by_class"]:
        parts = "、".join(f"{name} {100 * share:.0f}%" for name, share in depth["different_pixels_by_class"].items())
        print(f"            差异像素的语义类别：{parts}")
    print(f"  语义分割  完全相同的像素 {100 * images['semantic']['share_identical']:.2f}%")
    print(f"  实例分割  完全相同的像素 {100 * images['instance']['share_identical']:.2f}%（按 track_id 比较）")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"完整结果已写入 {args.json}")


if __name__ == "__main__":
    main()
