#!/usr/bin/env python3
"""批量执行一个目录里的 .xosc 场景：逐个采集，再做一致性检查，最后汇总成一张表。

用法（先启动 CARLA 服务器）：
    # 先生成一批具体场景
    python scripts/04_generate_scenarios.py all --method lhs -n 6 --seed 0 --out scenarios/generated/demo
    # 再逐个采集并检查
    python scripts/04_run_scenarios.py scenarios/generated/demo --out data/scn/demo

    # 只检查已经采好的一段数据
    python scripts/04_run_scenarios.py --check-only data/scn/demo/lead_brake_000

为什么每个场景要起一个新的 Python 进程（而不是在一个循环里调用 run_capture）：
  这是步骤 3 用实验确定的硬性规则。同一个进程里跑第二次采集，Traffic Manager 和
  ScenarioRunner 的全局状态会带进来，轨迹不再可复现；反复重新加载地图还会段错误。
  所以这里用 subprocess 逐个调用 scripts/03_capture.py。

"一致性检查"回答的问题：场景文件里写的参数（间距、减速度、行人速度 ……），仿真里真的发生了吗？
它从采到的逐帧位置里量出实际值，与设定值对比（计算在 scenarios/conformance.py）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

from scenarios.conformance import check_conformance, format_table, load_sequence
from scenarios.logical import Site

HERE = os.path.dirname(os.path.abspath(__file__))


def check_sequence(seq_dir: str):
    """对一段已采集的数据做一致性检查，返回 (行列表, meta)。"""
    meta, records = load_sequence(seq_dir)
    scenario = meta.get("scenario") or {}
    # 选址写在 meta 里（来自生成器的旁注文件）。没有的话 check_conformance 会退回默认选址，
    # 那样"预测值"几行只对默认道路成立。
    site = Site(**scenario["site"]) if scenario.get("site") else None
    return check_conformance(meta, records, site=site), meta


def worst_relative_deviation(rows) -> float:
    """这段数据里"设定值对实测值"相对偏差的最大绝对值；没有可比较的行时返回 nan。"""
    values = [abs(r.rel_dev) for r in rows if getattr(r, "rel_dev", None) is not None]
    return max(values) if values else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xosc_dir", nargs="?", help="放 .xosc 的目录（会递归查找）")
    ap.add_argument("--out", default="data/scn/batch", help="输出根目录，每个场景一个子目录")
    ap.add_argument("--config", default="configs/scenario_clear_noon.yaml", help="采集配置（相机、天气等）")
    ap.add_argument("--weather", default=None, help="覆盖天气预设，例如 HardRainNoon")
    ap.add_argument("--limit", type=int, default=None, help="最多执行多少个场景")
    ap.add_argument("--check-only", default=None, metavar="SEQ_DIR", help="不采集，只检查这段已有的数据")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    args = ap.parse_args()

    if args.check_only:
        rows, meta = check_sequence(args.check_only)
        print(format_table(rows))
        return 0
    if not args.xosc_dir:
        ap.error("需要给出 xosc_dir，或者用 --check-only")

    files = sorted(glob.glob(os.path.join(args.xosc_dir, "**", "*.xosc"), recursive=True))[: args.limit]
    if not files:
        print(f"{args.xosc_dir} 下没有 .xosc 文件", file=sys.stderr)
        return 1

    summary = []
    for i, xosc in enumerate(files, 1):
        scenario_id = os.path.splitext(os.path.basename(xosc))[0]
        seq_dir = os.path.join(args.out, scenario_id)
        print(f"\n===== [{i}/{len(files)}] {scenario_id} =====")
        command = [sys.executable, "-u", os.path.join(HERE, "03_capture.py"), args.config, "--xosc", xosc,
                   "--out", seq_dir, "--port", str(args.port), "--tm-port", str(args.tm_port)]
        if args.weather:
            command += ["--weather", args.weather]
        started = time.time()
        # 独立进程：见文件开头的说明。输出不逐行转发，只在失败时打印末尾，避免刷屏。
        result = subprocess.run(command, capture_output=True, text=True)
        entry = dict(id=scenario_id, ok=result.returncode == 0, seconds=round(time.time() - started, 1))
        if result.returncode != 0:
            print("采集失败，输出末尾：\n" + "\n".join((result.stdout + result.stderr).splitlines()[-15:]))
            summary.append(entry)
            continue
        rows, meta = check_sequence(seq_dir)
        print(format_table(rows))
        scenario = meta["scenario"]
        entry.update(
            logical=scenario.get("name"), frames=meta.get("frames"),
            end_frame=scenario.get("end_frame"), end_reason=scenario.get("end_reason"),
            worst_rel_dev=worst_relative_deviation(rows),
            # 一致性检查里"疑似碰撞"那一行的实测值是布尔量
            collision=any("碰撞" in r.quantity and r.measured is True for r in rows),
            unlabeled_non_actor=meta["stats"]["unlabeled_non_actor_fraction"],
        )
        summary.append(entry)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n===== 汇总 =====")
    print(f"{'场景':<28}{'成功':<6}{'帧数':<6}{'结束原因':<20}{'最大相对偏差':<14}{'漏标像素':<10}{'耗时/s'}")
    for e in summary:
        dev = e.get("worst_rel_dev")
        dev_text = "-" if dev is None or dev != dev else f"{100 * dev:.1f}%"
        print(f"{e['id']:<30}{'是' if e['ok'] else '否':<7}{str(e.get('frames', '-')):<8}"
              f"{str(e.get('end_reason', '-')):<24}{dev_text:<20}{str(e.get('unlabeled_non_actor', '-')):<14}{e['seconds']}")
    print(f"\n汇总已写入 {os.path.join(args.out, 'summary.json')}")
    return 0 if all(e["ok"] for e in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
