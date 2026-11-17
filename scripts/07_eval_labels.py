#!/usr/bin/env python3
"""步骤 7d：标签一致性评估——生成视频之后，CARLA 的真值标签还成立吗？

用法：
    python scripts/07_eval_labels.py --jobs data/cosmos_jobs/smoke --dets <检测 JSONL 目录> \\
        --videos data/step7/videos --out <输出目录> [--score-thr 0.5] [--iou 0.5] \\
        [--bins 0,10,20,30,inf] [--failures 8] [--ref-score 0.25] [--ref-iou 0.3]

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
from evaluation.gt import GtBox, load_job_gt
# 检测文件 ↔ job 的对应规则与 scripts/07_legacy_crosscheck.py 共用，放在包里（理由见 evaluation/inputs.py）
from evaluation.inputs import InputError, check_header_against_job, job_for_header, load_jobs, video_name


def parse_bins(text: str) -> Tuple[float, ...]:
    """"0,10,20,30,inf" → (0.0, 10.0, 20.0, 30.0, inf)。必须严格递增（binned_rates 也会再查一次）。"""
    try:
        edges = tuple(float(s) for s in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--bins 应是逗号分隔的数（可含 inf），收到 {text!r}") from None
    if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise argparse.ArgumentTypeError(f"--bins 至少两个边界且严格递增，收到 {text!r}")
    return edges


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
    ap.add_argument("--ref-score", type=float, default=E.DEFAULT_REF_SCORE,
                    help="判断误报'原视频就有'时，原视频同位置检测的最低分（默认 0.25）")
    ap.add_argument("--ref-iou", type=float, default=E.DEFAULT_REF_IOU,
                    help="判断误报'原视频就有'时，与原视频同位置检测的最低 IoU（默认 0.3）")
    args = ap.parse_args()

    config = E.EvalConfig(score_thr=args.score_thr, iou_thr=args.iou, bins_m=tuple(args.bins),
                          ref_score=args.ref_score, ref_iou=args.ref_iou)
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
            job=job.name if is_gen else None, video_file=header["video"], data_frames=job.data_frames,
            det_score_thresh=float(header["score_thresh"]))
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
    try:
        sys.exit(main())
    except InputError as e:
        # 检测文件与任务包对不上是"用法错误"，打印一行原因退出即可，不需要整段 traceback
        sys.exit(f"错误：{e}")
