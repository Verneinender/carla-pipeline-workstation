#!/usr/bin/env python3
"""步骤 4：从逻辑场景批量生成具体场景（.xosc + 同名 .json 旁注）。不需要 CARLA 服务器。

用法：
    # 每个逻辑场景用拉丁超立方采 20 个，种子 0，写到 scenarios/generated/<名字>/
    conda run -n carla python scripts/04_generate_scenarios.py all --method lhs -n 20 --seed 0
    # 只生成切入场景，网格采样，预算 64 个
    conda run -n carla python scripts/04_generate_scenarios.py cut_in --method grid -n 64
    # 换一条路（道路 1，车道 -2，自车起点 s=15）
    conda run -n carla python scripts/04_generate_scenarios.py lead_brake --road 1 --lane -2 --start-s 15
    # 重新生成 scenarios/examples/ 里的三个默认参数例子
    conda run -n carla python scripts/04_generate_scenarios.py all --examples

每个具体场景写两份文件：
    <id>.xosc  交给 ScenarioRunner 执行的 OpenSCENARIO 1.0 文件（参数已代入为具体数值）
    <id>.json  旁注：逻辑场景名、ISO 34502 类别、全部参数、选址、种子、scenariogeneration 版本、
               以及按参数预测的关键事件时刻。采集端（capture/）读其中的 name 和 params 写进 meta.json。

合理性检查和弧长换算用路网：默认读 data/maps/Town10HD_Opt.xodr（scripts/04_export_opendrive.py 导出的，
不入库）；文件不存在时，Town10HD_Opt 的道路 10/1/5 用 scenarios/logical.py 里内置的几何（与 .xodr 逐字相同，
生成的文件完全一样），旁注的 derived.geometry_source 记录用的是哪一种。
"""
import argparse
import json
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenarios.logical import LOGICAL_SCENARIOS, Site  # noqa: E402
from scenarios.opendrive import load_opendrive  # noqa: E402
from scenarios.sampling import coverage, format_coverage, sample_scenarios  # noqa: E402

DEFAULT_XODR = ROOT / "data" / "maps" / "Town10HD_Opt.xodr"
EXAMPLES_DIR = ROOT / "scenarios" / "examples"


def sidecar(logical, params: dict, site: Site, network, seed, method, index) -> dict:
    """旁注 .json 的内容。name / params 两个键名是与采集端约定的（capture/scenario.py 读它们）。"""
    pred = None
    try:
        pred = logical.predict(params, site, network)
    except ValueError:
        pass
    events = {}
    if pred is not None:
        events = {k: (None if v is None else round(v, 3)) for k, v in pred.events.items()}
    return {
        "name": logical.name,
        "title": logical.title,
        "iso34502_category": logical.iso34502_category,
        "iso34502_label": logical.iso34502_label,
        "params": params,
        "param_units": {s.name: s.unit for s in logical.params},
        "site": site.to_dict(),
        "sampling": {"method": method, "seed": seed, "index": index},
        "scenariogeneration_version": metadata.version("scenariogeneration"),
        "predicted_events": events,   # 事件时刻（秒）；带 _m 后缀的是距离（米）
        "predicted_min_center_gap_m": None if pred is None else round(pred.min_center_gap_m, 3),
        # 由参数换算、实际写进 xosc 的数值（各实体的 s、触发阈值……）和几何来源（xodr / builtin_town10）
        "derived": logical.derived(params, site, network),
        "note": ("位置/间距类参数是沿自车车道中心线的弧长，触发距离是中心直线距离；"
                 "预测是理想运动学，与仿真会有小偏差"),
    }


def write_pair(logical, params, site, network, out_dir: Path, stem: str, seed, method, index):
    xosc_path = logical.write(out_dir / f"{stem}.xosc", params, site, network)
    info = sidecar(logical, params, site, network, seed, method, index)
    (out_dir / f"{stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return xosc_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", choices=sorted(LOGICAL_SCENARIOS) + ["all"])
    ap.add_argument("--method", choices=["lhs", "grid"], default="lhs")
    ap.add_argument("-n", type=int, default=20, help="样本数（grid 时是预算上限）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="输出目录（默认 scenarios/generated/<名字>/）")
    ap.add_argument("--xodr", type=Path, default=DEFAULT_XODR, help="用于合理性检查的 .xodr")
    ap.add_argument("--road", type=int, default=None, help="覆盖默认选址的道路 id")
    ap.add_argument("--lane", type=int, default=None, help="覆盖默认选址的自车车道 id")
    ap.add_argument("--start-s", type=float, default=None, help="覆盖默认选址的自车起点 s（米）")
    ap.add_argument("--coverage-bins", type=int, default=5, help="覆盖率每个参数分几段")
    ap.add_argument("--allow-warnings", action="store_true",
                    help="保留只有 warning（预测相撞、演不完）的组合")
    ap.add_argument("--examples", action="store_true",
                    help="不采样，只把默认参数写进 scenarios/examples/")
    args = ap.parse_args()

    network = None
    if args.xodr and args.xodr.is_file():
        network = load_opendrive(args.xodr)
        print(f"合理性检查使用路网 {args.xodr}")
    else:
        print(f"没有找到 {args.xodr}，Town10HD_Opt 的道路 10/1/5 使用内置几何")

    names = sorted(LOGICAL_SCENARIOS) if args.scenario == "all" else [args.scenario]
    for name in names:
        logical = LOGICAL_SCENARIOS[name]
        d = logical.default_site
        site = Site(args.road if args.road is not None else d.road_id,
                    args.lane if args.lane is not None else d.lane_id,
                    args.start_s if args.start_s is not None else d.start_s_m, d.map_name)

        if args.examples:
            params = logical.defaults()
            issues = logical.check(params, site, network)
            for i in issues:
                print(f"  [{i.level}] {i.code}: {i.message}")
            # 入库的例子不依赖本机有没有 .xodr：一律用内置几何生成（与 .xodr 生成的文件内容相同，
            # 只有注释里的几何来源不同），这样任何机器上重新生成都逐字一致
            path = write_pair(logical, params, site, None, EXAMPLES_DIR, name, None, "defaults", 0)
            print(f"写出 {path.relative_to(ROOT)}")
            continue

        out_dir = args.out if args.out is not None else ROOT / "scenarios" / "generated" / name
        if args.out is not None and len(names) > 1:
            out_dir = args.out / name
        res = sample_scenarios(logical, args.method, args.n, args.seed, site, network,
                               strict=not args.allow_warnings)
        for i, params in enumerate(res.kept):
            write_pair(logical, params, site, network, out_dir, f"{name}_{i:04d}", args.seed, args.method, i)
        print(res.summary())
        print(f"  写出 {len(res.kept)} 个场景到 {out_dir}")
        if res.kept:
            print(format_coverage(coverage(res.kept, logical.sampled_params, args.coverage_bins)))


if __name__ == "__main__":
    main()
