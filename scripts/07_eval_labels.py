#!/usr/bin/env python3
"""步骤 7d：标签一致性评估——生成视频之后，CARLA 的真值标签还成立吗？

用法：
    python scripts/07_eval_labels.py --jobs data/cosmos_jobs/smoke --dets <检测 JSONL 目录> \\
        --videos data/step7/videos --out <输出目录> [--score-thr 0.5] [--iou 0.5] \\
        [--bins 0,10,20,30,inf] [--failures 8]

输入
- --dets：检测结果目录，里面每个 *.jsonl 是一段视频的逐帧检测（格式见 evaluation/detections.py）。
  文件头的 role 是 "carla"（送进 Cosmos 的原视频）或 "generated"（Cosmos 生成的视频）。
- --jobs：Cosmos 任务包（<包>/<场景>__<变体>/job.json），用来找每段视频的数据帧和真值。
  生成视频用文件头里的 job；carla 原视频不属于某个变体，用该场景任一变体的 job，并核对各变体窗口相同。
- --videos：视频文件目录，只用来画失败样例（找不到某段视频就跳过它的拼图，不中断）。

输出（--out 目录，详见 evaluation/report.py）：per_video.csv、groups.csv、paired.csv、gt_detail.csv、
summary.md、survival_by_distance.png、failures/*.jpg。结束时把 summary.md 打印到终端。

不需要 CARLA 服务器，也不需要 GPU：检测已经在云端跑完，这里只读 JSONL 和标签、在 CPU 上算指标。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Tuple

from evaluation import evaluate as E
from evaluation import report as R
from evaluation.detections import read_detections
from evaluation.gt import GtBox, JobInfo, load_job, load_job_gt


def parse_bins(text: str) -> Tuple[float, ...]:
    """"0,10,20,30,inf" → (0.0, 10.0, 20.0, 30.0, inf)。必须严格递增（binned_rates 也会再查一次）。"""
    try:
        edges = tuple(float(s) for s in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--bins 应是逗号分隔的数（可含 inf），收到 {text!r}") from None
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise argparse.ArgumentTypeError(f"--bins 至少两个边界且严格递增，收到 {text!r}")
    return edges


def load_jobs(jobs_dir: str) -> Dict[str, JobInfo]:
    """任务名 → JobInfo。下划线开头的目录（_controls）不是任务，glob 的 */job.json 自然不会匹配到它。"""
    jobs = {}
    for path in sorted(glob.glob(os.path.join(jobs_dir, "*", "job.json"))):
        job = load_job(path)
        jobs[job.name] = job
    if not jobs:
        raise SystemExit(f"{jobs_dir} 下没有 */job.json")
    return jobs


def job_for_header(header: dict, jobs: Dict[str, JobInfo], det_path: str) -> JobInfo:
    """找出一个检测文件对应的 job。

    - generated：文件头的 job 就是任务名，直接查。
    - carla：原视频按场景共用，没有自己的 job。取该场景的全部变体，核对 data_frames、分辨率完全相同
      （否则说明这些变体的窗口不同，原视频只可能对应其中一个，不能随便挑），然后用名字排第一的那个取真值。
    """
    if header["role"] == E.ROLE_GENERATED:
        job = jobs.get(header["job"])
        if job is None:
            raise SystemExit(f"{det_path}：文件头的 job {header['job']!r} 不在任务包里（已有 {sorted(jobs)}）")
        return job
    same_scene = [jobs[name] for name in sorted(jobs) if jobs[name].scene == header["scene"]]
    if not same_scene:
        raise SystemExit(f"{det_path}：任务包里没有场景 {header['scene']!r} 的任务")
    first = same_scene[0]
    for other in same_scene[1:]:
        if (other.data_frames, other.width, other.height) != (first.data_frames, first.width, first.height):
            raise SystemExit(f"{det_path}：场景 {header['scene']} 的变体 {first.name} 与 {other.name} 窗口或分辨率不同，"
                             f"不知道原视频对应哪一个")
    return first


def check_header_against_job(header: dict, job: JobInfo, det_path: str) -> None:
    """帧数、分辨率必须与 job 一致。不一致就报错，不缩放、不截断——错位的评估比没有评估更糟。"""
    expected = (len(job.data_frames), job.width, job.height)
    got = (header["frames"], header["width"], header["height"])
    if got != expected:
        raise SystemExit(f"{det_path}：检测文件 (帧数, 宽, 高) = {got}，job {job.name} 是 {expected}")


def video_name(header: dict) -> str:
    """结果里的视频名，与 data/step7/videos 的命名约定相同：carla__<场景>、<任务名>__<控制组合>。"""
    if header["role"] == E.ROLE_CARLA:
        return f"carla__{header['scene']}"
    return f"{header['job']}__{header['combo']}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, help="Cosmos 任务包目录（含 <场景>__<变体>/job.json）")
    ap.add_argument("--dets", required=True, help="检测结果目录（*.jsonl）")
    ap.add_argument("--videos", default=None, help="视频目录，画失败样例用；不给就不画")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--score-thr", type=float, default=E.DEFAULT_SCORE_THR, help="工作点的分数阈值（默认 0.5）")
    ap.add_argument("--iou", type=float, default=E.DEFAULT_IOU_THR, help="工作点的 IoU 阈值（默认 0.5）")
    ap.add_argument("--bins", type=parse_bins, default=E.DEFAULT_BINS_M,
                    help="距离分桶边界（米），逗号分隔，默认 0,10,20,30,inf")
    ap.add_argument("--failures", type=int, default=8, help="每段视频最多画几帧失败样例，0 = 不画（默认 8）")
    args = ap.parse_args()

    config = E.EvalConfig(score_thr=args.score_thr, iou_thr=args.iou, bins_m=tuple(args.bins))
    jobs = load_jobs(args.jobs)
    det_paths = sorted(glob.glob(os.path.join(args.dets, "*.jsonl")))
    if not det_paths:
        raise SystemExit(f"{args.dets} 下没有 *.jsonl")

    gt_cache: Dict[str, List[List[GtBox]]] = {}
    results: List[E.VideoResult] = []
    sizes: Dict[str, Tuple[int, int]] = {}
    seen: Dict[str, str] = {}
    for path in det_paths:
        header, det_frames = read_detections(path)
        job = job_for_header(header, jobs, path)
        check_header_against_job(header, job, path)
        name = video_name(header)
        if name in seen:
            raise SystemExit(f"{path} 与 {seen[name]} 是同一段视频 {name} 的检测结果，只能留一个")
        seen[name] = path
        if job.name not in gt_cache:
            gt_cache[job.name] = load_job_gt(job)
        is_gen = header["role"] == E.ROLE_GENERATED
        info = E.VideoInfo(
            name=name, role=header["role"], scene=header["scene"],
            variant=job.variant if is_gen else None, combo=header["combo"] if is_gen else None,
            job=job.name if is_gen else None, video_file=header["video"], data_frames=job.data_frames)
        result = E.evaluate_video(info, gt_cache[job.name], det_frames, config)
        results.append(result)
        sizes[name] = (header["width"], header["height"])
        v = result.classes
        print(f"{name:45s} job={job.name:40s} "
              + "  ".join(f"{c}: {v[c].num_survived}/{v[c].num_gt} 幻觉 {v[c].num_hallucinated}" for c in v))

    groups = E.aggregate_groups(results)
    pairs = E.compare_pairs(results)
    context = {
        "检测结果": os.path.abspath(args.dets) + f"（{len(det_paths)} 个文件）",
        "任务包": os.path.abspath(args.jobs),
        "视频目录": os.path.abspath(args.videos) if args.videos else "未给（不画失败样例）",
    }
    summary = R.write_report(args.out, results, groups, pairs, config, videos_dir=args.videos,
                             max_failures=args.failures if args.videos else 0, sizes=sizes, context=context)
    print()
    print(f"输出目录：{os.path.abspath(args.out)}")
    print()
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
