#!/usr/bin/env python3
"""为 Cosmos Transfer2.5 零样本推理生成任务包（路线图步骤 6）。不需要 CARLA 服务器，也不需要 GPU。

对每个场景：按"场景参与者离自车最近的帧"选一个 93 帧窗口，导出这个窗口的控制视频（同一场景只导出一次），
再为每种外观变体（提示词）写一个任务目录：官方格式的 spec（每种控制组合一个）和 job.json（帧号映射）。

用法：
    python scripts/06_make_cosmos_jobs.py --name smoke --pack
    python scripts/06_make_cosmos_jobs.py --scenes cut_in_0003 --variants night --combos edge seg_instance
    python scripts/06_make_cosmos_jobs.py --list --scenes all       # 只看每个场景选中的窗口，不导出视频

--pack 把整个输出目录打成 <out>.tar（不压缩：mp4 已经压缩过，再压没有意义），拷到云端解包即可用 cloud/run_jobs.py 跑。
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import time

from conditioning.jobs import COMBOS, DEFAULT_COMBOS, NUM_FRAMES, PROMPTS, build_job, scene_window, word_count
from conditioning.video import video_info

DEFAULT_SCENES = ("cut_in_0000", "lead_brake_0000", "pedestrian_crossing_0000")


def pack(out: str) -> str:
    """把 out 目录打成同名 .tar，包内顶层目录是 out 的目录名（解包后得到同样的结构，相对路径不变）。"""
    out = os.path.normpath(out)
    tar_path = out + ".tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(out, arcname=os.path.basename(out))
    return tar_path


def window_line(scene: str, w) -> str:
    vis = f"{w['visible_frames_in_window']}/{w['num_frames']}"
    line = (f"| {scene} | {','.join(w['target_roles'])} | {w['frames_total']} | {w['rule']} | {w['center_frame']} | "
            f"{w['center_distance_m']:.2f} | [{w['start']}, {w['start'] + w['num_frames'] - 1}] | {vis} |")
    return line


def warn_fallback(scene: str, w) -> None:
    if w["fallback"]:
        print(f"警告：{scene} 的目标全程不可见，窗口按所有帧里最近选（fallback），这段对评估价值有限", flush=True)


def list_windows(data_root: str, scenes, num_frames: int) -> int:
    print("| 场景 | 目标 | 总帧数 | 规则 | 中心帧 | 最近距离 m | 窗口 | 窗口内可见帧 |")
    print("|---|---|---|---|---|---|---|---|")
    fallbacks = []
    for scene in scenes:
        w = scene_window(os.path.join(data_root, scene), num_frames)
        print(window_line(scene, w), flush=True)
        if w["fallback"]:
            fallbacks.append(scene)
    for scene in fallbacks:
        print(f"警告：{scene} 的目标全程不可见，用了 fallback（所有帧里最近）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=os.path.join("data", "scn", "final"), help="场景数据的根目录")
    ap.add_argument("--scenes", nargs="+", default=list(DEFAULT_SCENES),
                    help="场景目录名（默认每类取 0000）；all = 数据根目录下所有含 meta.json 的子目录")
    ap.add_argument("--variants", nargs="+", default=list(PROMPTS), choices=sorted(PROMPTS), help="外观变体")
    ap.add_argument("--combos", nargs="+", default=list(DEFAULT_COMBOS), choices=sorted(COMBOS), help="控制组合")
    ap.add_argument("--name", default="default", help="任务包名字，输出到 data/cosmos_jobs/<名字>")
    ap.add_argument("--out", default=None, help="输出目录（给了就忽略 --name）")
    ap.add_argument("--num-frames", type=int, default=NUM_FRAMES, help="窗口帧数（默认 93 = 官方一个 chunk）")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--pack", action="store_true", help="打包成 <out>.tar 并打印大小")
    ap.add_argument("--list", action="store_true", help="只打印每个场景选中的窗口，不导出视频、不写任务")
    args = ap.parse_args()
    if args.scenes == ["all"]:
        args.scenes = sorted(d for d in os.listdir(args.data_root)
                             if os.path.isfile(os.path.join(args.data_root, d, "meta.json")))
    if args.list:
        return list_windows(args.data_root, args.scenes, args.num_frames)

    out = args.out or os.path.join("data", "cosmos_jobs", args.name)
    os.makedirs(out, exist_ok=True)
    for v in args.variants:
        print(f"变体 {v}：提示词 {word_count(PROMPTS[v])} 词", flush=True)

    t0 = time.time()
    for scene in args.scenes:
        src = os.path.join(args.data_root, scene)
        for k, variant in enumerate(args.variants):
            job = build_job(src, out, variant, seed=args.seed, num_frames=args.num_frames, combos=args.combos)
            if k == 0:
                w = job["window"]
                print(f"{scene}：{job['source']['frames_total']} 帧；目标 {w['target_roles']}"
                      f"（track {w['target_track_ids']}）按 {w['rule']} 最近 {w['center_distance_m']:.2f} m "
                      f"在第 {w['center_frame']} 帧；窗口 [{w['start']}, {w['start'] + w['num_frames'] - 1}]，"
                      f"窗口内可见 {w['visible_frames_in_window']}/{w['num_frames']} 帧", flush=True)
                warn_fallback(scene, w)
        # 检查导出的控制视频：帧数、分辨率（实际解码数帧，不信容器里的估计值）
        ctrl_dir = os.path.join(out, "_controls", scene)
        for fn in sorted(os.listdir(ctrl_dir)):
            if fn.endswith(".mp4"):
                info = video_info(os.path.join(ctrl_dir, fn))
                ok = info["frames"] == args.num_frames
                print(f"    {fn:13s} {info['frames']} 帧 {info['width']}×{info['height']} {info['fps']:g} fps "
                      f"{info['bytes'] / 1e6:6.2f} MB{'' if ok else '  <-- 帧数不对！'}", flush=True)
                if not ok:
                    return 1
    print(f"生成 {len(args.scenes) * len(args.variants)} 个任务到 {out}，用时 {time.time() - t0:.0f} 秒")

    if args.pack:
        tar_path = pack(out)
        print(f"打包：{tar_path}，{os.path.getsize(tar_path) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
