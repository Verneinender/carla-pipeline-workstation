#!/usr/bin/env python3
"""在云端逐个运行 Cosmos Transfer2.5 推理任务（scripts/06_make_cosmos_jobs.py 生成、解包后的任务目录）。

只用 Python 标准库：云端用系统自带的 python3 就能跑，不依赖本仓库的包，也不进官方的 .venv。
官方推理在子进程里跑（<repo>/.venv/bin/python examples/inference.py），本脚本只负责调度和记录。

    python3 cloud/run_jobs.py /root/autodl-tmp/jobs/smoke                     # 全部 spec
    python3 cloud/run_jobs.py /root/autodl-tmp/jobs/smoke --only '*__clear_noon__edge'
    python3 cloud/run_jobs.py /root/autodl-tmp/jobs/smoke --model edge/distilled --only edge
    python3 cloud/run_jobs.py /root/autodl-tmp/jobs/smoke --dry-run           # 只打印命令

每个 spec 的结果追加一行到 <任务根目录>/results.jsonl：墙钟时间、nvidia-smi 峰值显存、返回码，
以及 ffprobe 对输入 rgb.mp4 和生成视频的帧数 / 分辨率 / fps 的比较——用来验证"输出第 k 帧 = 输入第 k 帧"的前提
（官方代码看起来保证帧数相同、分辨率缩回输入大小、fps 照抄输入，但这只是读代码的结论，要在这里实测）。
输出视频已经存在时跳过（可以中断后重跑）。

以下未在云端验证：官方命令行参数名（--disable-guardrails、--model、--num-steps 来自读代码）、nvidia-smi 采样方式。
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DISTILLED_STEPS = 4      # 官方 distilled 模型按 4 步采样训练（docs/inference.md）


# ---------------------------------------------------------------------------
# 纯函数（tests/test_jobs.py 有测试）
# ---------------------------------------------------------------------------

def output_subdir(combo: str, model: Optional[str]) -> str:
    """输出子目录名，与 conditioning.jobs.output_relpath 的规则一致。"""
    return combo if not model else f"{combo}__{model.replace('/', '-')}"


def inference_command(python: str, repo: str, spec: str, out_dir: str, model: Optional[str]) -> List[str]:
    """官方推理命令。

    --disable-guardrails：关掉安全护栏。护栏要另外下载约 8 GB（Cosmos-Guardrail1 + Qwen3Guard），
    而且视频护栏带一个人脸模糊后处理（RetinaFaceFilter）会改写生成帧——我们要逐帧比较标签，不能让它动画面。
    --model 只在 distilled 时需要：基础模型的单控制 checkpoint 由 spec 里出现的控制键决定，不看 --model。
    """
    cmd = [python, os.path.join(repo, "examples", "inference.py"), "-i", spec, "-o", out_dir, "--disable-guardrails"]
    if model:
        cmd += ["--model", model]
        if "distilled" in model:
            cmd += ["--num-steps", str(DISTILLED_STEPS)]
    return cmd


def _fps(text: Optional[str]) -> Optional[float]:
    if not text or text in ("0/0", "N/A"):
        return None
    num, _, den = text.partition("/")
    return float(num) / float(den or 1)


def parse_ffprobe(probe: Dict[str, Any]) -> Dict[str, Any]:
    """ffprobe -show_entries stream=... -of json 的输出 → {frames, width, height, fps}。帧数用 -count_frames 实际解码数出来的。"""
    s = probe["streams"][0]
    frames = s.get("nb_read_frames") or s.get("nb_frames")
    return {"frames": int(frames) if frames not in (None, "N/A") else None,
            "width": int(s["width"]), "height": int(s["height"]),
            "fps": _fps(s.get("r_frame_rate")) or _fps(s.get("avg_frame_rate"))}


def compare_videos(inp: Dict[str, Any], out: Dict[str, Any]) -> Dict[str, Any]:
    """输入与输出的帧数、分辨率、fps 是否一致。"""
    frames_match = inp["frames"] is not None and inp["frames"] == out["frames"]
    size_match = (inp["width"], inp["height"]) == (out["width"], out["height"])
    fps_match = (inp["fps"] is not None and out["fps"] is not None and abs(inp["fps"] - out["fps"]) < 0.01)
    return {"frames_match": frames_match, "size_match": size_match, "fps_match": fps_match,
            "all_match": frames_match and size_match and fps_match,
            "input": inp, "output": out}


def matches(name: str, patterns: Optional[List[str]]) -> bool:
    """--only 的匹配：含通配符时按 fnmatch，否则按子串。"""
    if not patterns:
        return True
    for p in patterns:
        if any(c in p for c in "*?[") and fnmatch.fnmatch(name, p):
            return True
        if not any(c in p for c in "*?[") and p in name:
            return True
    return False


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def ffprobe(path: str) -> Dict[str, Any]:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
           "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames", "-of", "json", path]
    return parse_ffprobe(json.loads(subprocess.check_output(cmd, text=True)))


def gpu_memory_used_mib(gpu: int) -> Optional[int]:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                                       "-i", str(gpu)], text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class PeakSampler:
    """后台线程每 interval_s 秒问一次 nvidia-smi，记录整张卡的显存占用峰值（MiB）。

    nvidia-smi 看到的是整张卡的占用，不只是推理进程的；所以同时记下启动前的基线，两者相减才是推理用掉的。
    采样间隔内的瞬时尖峰可能漏掉，峰值是下界。
    """

    def __init__(self, gpu: int, interval_s: float = 1.0):
        self.gpu, self.interval_s = gpu, interval_s
        self.peak: Optional[int] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            v = gpu_memory_used_mib(self.gpu)
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def find_jobs(root: str) -> List[str]:
    return sorted(os.path.join(root, d) for d in os.listdir(root)
                  if os.path.isfile(os.path.join(root, d, "job.json")))


def run_one(job_dir: str, job: Dict[str, Any], combo: str, args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    info = job["specs"][combo]
    spec_path = os.path.join(job_dir, info["file"])
    name = info["name"]
    if args.model and "distilled" in args.model and set(info["controls"]) != {"edge"}:
        print(f"跳过 {name}：distilled 模型只有 edge 一种")
        return None
    out_dir = os.path.join(job_dir, "outputs", output_subdir(combo, args.model))
    out_video = os.path.join(out_dir, f"{name}.mp4")
    if os.path.exists(out_video) and os.path.getsize(out_video) > 0:
        print(f"跳过 {name}：已有输出 {out_video}")
        return None
    cmd = inference_command(args.python, args.repo, os.path.abspath(spec_path), os.path.abspath(out_dir), args.model)
    print(f"运行 {name}\n  {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return None

    env = dict(os.environ)
    if args.model and "distilled" in args.model:
        # 官方只在这个开关打开时注册 edge/distilled（cosmos_transfer2/config.py 的 EXPERIMENTAL_CHECKPOINTS 分支）
        env["COSMOS_EXPERIMENTAL_CHECKPOINTS"] = "1"
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run_jobs.log")
    baseline = gpu_memory_used_mib(args.gpu)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as log, PeakSampler(args.gpu) as sampler:
        # cwd = 官方仓库：官方的 config_file 是相对仓库根目录的路径
        rc = subprocess.call(cmd, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    wall_s = time.time() - t0

    rec: Dict[str, Any] = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "job": os.path.basename(job_dir), "combo": combo, "name": name, "model": args.model or "default",
        "spec": os.path.relpath(spec_path, args.root), "command": cmd, "returncode": rc,
        "wall_s": round(wall_s, 1), "vram_baseline_mib": baseline, "vram_peak_mib": sampler.peak,
        "output": os.path.relpath(out_video, args.root) if os.path.exists(out_video) else None,
        "log": os.path.relpath(log_path, args.root),
    }
    if rc == 0 and os.path.exists(out_video):
        with open(spec_path, encoding="utf-8") as f:
            spec = json.load(f)
        in_video = os.path.normpath(os.path.join(job_dir, spec["video_path"]))
        try:
            rec["video_check"] = compare_videos(ffprobe(in_video), ffprobe(out_video))
        except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as e:
            rec["video_check"] = {"error": repr(e)}
    status = "成功" if rc == 0 else f"失败（返回码 {rc}，看 {log_path}）"
    vc = rec.get("video_check", {})
    print(f"  {status}，{wall_s:.0f} 秒，峰值显存 {sampler.peak} MiB（基线 {baseline}）"
          + (f"，帧/尺寸/fps 一致：{vc.get('all_match')}" if vc else ""), flush=True)
    return rec


def main() -> int:
    default_repo = os.environ.get("COSMOS_REPO", "/root/autodl-tmp/cosmos/cosmos-transfer2.5")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="任务根目录（解包后的 data/cosmos_jobs/<名字>）")
    ap.add_argument("--repo", default=default_repo, help="官方 cosmos-transfer2.5 仓库（默认 $COSMOS_REPO）")
    ap.add_argument("--python", default=None, help="官方环境的 python，默认 <repo>/.venv/bin/python")
    ap.add_argument("--model", default=None, help="模型变体，例如 edge/distilled；不给 = 基础模型")
    ap.add_argument("--only", nargs="+", default=None,
                    help="只跑 name 匹配的 spec（name = <场景>__<变体>__<组合>）；含 * ? [ 时按通配符，否则按子串")
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi 采样哪块卡")
    ap.add_argument("--results", default=None, help="结果文件，默认 <root>/results.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="只打印要跑的命令")
    ap.add_argument("--stop-on-error", action="store_true", help="某个 spec 失败就停（默认继续下一个）")
    args = ap.parse_args()
    args.root = os.path.abspath(args.root)
    args.repo = os.path.abspath(args.repo)
    args.python = args.python or os.path.join(args.repo, ".venv", "bin", "python")

    if not args.dry_run:
        for path, what in ((args.python, "官方环境的 python"), (os.path.join(args.repo, "examples", "inference.py"), "官方推理脚本")):
            if not os.path.exists(path):
                print(f"找不到{what}：{path}。先跑 cloud/setup_autodl.sh，或用 --repo / --python 指定。", file=sys.stderr)
                return 2
        if shutil.which("ffprobe") is None:
            print("警告：没有 ffprobe（apt install ffmpeg），将无法检查输出的帧数和分辨率", file=sys.stderr)
        if not os.environ.get("HF_TOKEN"):
            print("警告：没有设置 HF_TOKEN；权重若未预下载，推理时下载 gated 仓库会失败", file=sys.stderr)

    results_path = args.results or os.path.join(args.root, "results.jsonl")
    jobs = find_jobs(args.root)
    if not jobs:
        print(f"{args.root} 下没有任务目录（含 job.json 的子目录）", file=sys.stderr)
        return 2
    n_run = n_fail = 0
    for job_dir in jobs:
        with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
            job = json.load(f)
        for combo, info in job["specs"].items():
            if not matches(info["name"], args.only):
                continue
            rec = run_one(job_dir, job, combo, args)
            if rec is None:
                continue
            n_run += 1
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec["returncode"] != 0:
                n_fail += 1
                if args.stop_on_error:
                    print("遇到失败，停止（--stop-on-error）")
                    return 1
    print(f"完成：运行 {n_run} 个，失败 {n_fail} 个；记录在 {results_path}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
