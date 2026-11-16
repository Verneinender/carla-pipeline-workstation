#!/usr/bin/env python3
"""按配置文件采集一段数据。

用法（先启动 CARLA 服务器）：
    python scripts/03_capture.py configs/clear_noon.yaml
    python scripts/03_capture.py configs/clear_noon.yaml --out data/seq_a --seed 3
    python scripts/03_capture.py configs/clear_noon.yaml --weather WetSunset --out data/wet_sunset
    python scripts/03_capture.py configs/scenario_clear_noon.yaml --xosc path/to/lead_brake.xosc --out data/scn/a

给了 --xosc（或配置里 scenario.xosc 非空）时，交通由 OpenSCENARIO 场景决定，而不是随机交通；
需要 ScenarioRunner（见 capture/scenario.py）。场景提前结束时采集也提前结束。

每次运行都是一次独立的采集：会重新加载地图，所以服务器里原有的东西会被清空。
同一份配置和同一个种子，两次运行得到的交通完全相同。

这个脚本只负责解析命令行，真正的工作在 capture/recorder.py 里。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from capture.config import load_config
from capture.recorder import run_capture


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="YAML 配置文件，例如 configs/clear_noon.yaml")
    ap.add_argument("--out", default="", help="输出目录；默认 data/<配置里的 name>")
    # 下面三个参数用来临时覆盖配置里的值，方便做"只改一个量"的对比实验
    ap.add_argument("--seed", type=int, default=None, help="覆盖配置里的 seed")
    ap.add_argument("--weather", default=None, help="覆盖配置里的天气预设，例如 HardRainNoon")
    ap.add_argument("--duration", type=float, default=None, help="覆盖配置里的 duration_s（秒）")
    ap.add_argument("--xosc", default=None,
                    help="设置/覆盖配置里的 scenario.xosc：用这个 OpenSCENARIO 文件代替随机交通（相对路径相对于当前目录）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.weather is not None:
        cfg.weather.preset = args.weather
        cfg.weather.overrides = {}          # 换了预设，原来针对旧预设的覆盖项就不再适用
        cfg.name = args.weather
    if args.duration is not None:
        cfg.duration_s = args.duration
    if args.xosc is not None:
        cfg.scenario.xosc = args.xosc
    cfg.validate()

    out_dir = args.out or os.path.join("data", cfg.name)
    # 不往已有数据的目录里写：两次采集的帧混在一起，是最难发现的一类数据错误
    if os.path.isdir(os.path.join(out_dir, "labels")) and os.listdir(os.path.join(out_dir, "labels")):
        print(f"输出目录 {out_dir} 里已经有数据。请换一个 --out，或者先手动移走旧数据。", file=sys.stderr)
        return 1

    started = time.time()
    meta = run_capture(cfg, out_dir, host=args.host, port=args.port, tm_port=args.tm_port)
    elapsed = time.time() - started
    print(f"完成：{meta['frames']} 帧 → {out_dir}（用时 {elapsed:.0f} 秒，{meta['frames'] / elapsed:.1f} 帧/秒）")
    print(json.dumps(meta["stats"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
