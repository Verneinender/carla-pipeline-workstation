#!/usr/bin/env python3
"""步骤 4 的准备：导出当前地图的 OpenDRIVE，统计路网，并验证我们对 OpenDRIVE 的理解。

用法（需要正在运行的 CARLA 服务器）：
    conda run -n carla python scripts/04_export_opendrive.py
    conda run -n carla python scripts/04_export_opendrive.py --step 1.0 --out data/maps/x.xodr

只做只读查询：不重新加载地图、不改世界设置、不生成 actor，所以可以和别的采集/实验进程共用服务器。

验证思路：CARLA 的 carla.Map.get_waypoint_xodr(road_id, lane_id, s) 是 CARLA 自己
（libcarla 的 OpenDRIVE 解析器）给出的"这条车道在 s 处的中心点"。
我们用 scenarios.opendrive 独立地算同一个点，再换到 CARLA 坐标比较。
在全部非路口道路的全部行车道上逐点比较，误差接近 0 就说明：
参考线几何、车道段、车道宽度、laneOffset、坐标系换算、行驶方向这几件事都理解对了。
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

from scenarios.opendrive import opendrive_to_carla, parse_opendrive


def connect_map(host: str, port: int, retries: int = 10, wait_s: float = 5.0):
    """连上服务器并取得 carla.Map。失败（服务器正忙于重新加载地图等）就等几秒重试。

    carla.Map 一旦取到就是客户端本地的对象（客户端自己解析了 OpenDRIVE），
    之后的 get_waypoint_xodr、to_opendrive 都在本地计算，服务器之后换地图也不影响它。
    """
    import carla  # 只在需要服务器的这里 import，模块其余部分保持纯 Python

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            client = carla.Client(host, port)
            client.set_timeout(30.0)
            return client.get_world().get_map()
        except RuntimeError as exc:  # carla 的超时、连接失败都是 RuntimeError
            last_error = exc
            print(f"  连接/读取地图失败（第 {attempt} 次）：{exc}；{wait_s:.0f} 秒后重试", file=sys.stderr)
            time.sleep(wait_s)
    raise SystemExit(f"无法从 {host}:{port} 取得地图：{last_error}")


def validate(network, carla_map, step_m: float, edge_margin_m: float):
    """逐点比较我们的车道中心与 CARLA 的 waypoint。返回统计字典。"""
    pos_err_m, yaw_err_deg = [], []
    skipped = {}
    worst = None  # (误差, road, lane, s)，用于追查

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1

    for road in network.roads.values():
        if road.in_junction:
            continue
        lanes = road.driving_lane_ids()
        # 取样点离道路两端留一点余量：恰好在端点上时 CARLA 可能返回相邻道路上的 waypoint
        s_values = np.arange(edge_margin_m, road.length - edge_margin_m + 1e-9, step_m)
        for lane_id in lanes:
            for s in s_values:
                s = float(s)
                try:
                    x, y, hdg = road.lane_center_point(lane_id, s)
                except NotImplementedError:
                    skip("几何类型不支持")
                    continue
                wp = carla_map.get_waypoint_xodr(road.id, lane_id, s)
                if wp is None:
                    skip("get_waypoint_xodr 返回 None")
                    continue
                if wp.road_id != road.id or wp.lane_id != lane_id:
                    skip("waypoint 落在别的道路/车道")
                    continue
                # 车辆朝向 = 参考线朝向，正编号车道（RHT）再转 180°
                hdg_drive = hdg if road.driving_direction(lane_id) > 0 else hdg + math.pi
                cx, cy, cyaw = opendrive_to_carla(x, y, hdg_drive)
                loc = wp.transform.location
                err = math.hypot(loc.x - cx, loc.y - cy)
                dyaw = (wp.transform.rotation.yaw - cyaw + 180.0) % 360.0 - 180.0
                pos_err_m.append(err)
                yaw_err_deg.append(abs(dyaw))
                if worst is None or err > worst[0]:
                    worst = (err, road.id, lane_id, s)
    pos = np.array(pos_err_m)
    yaw = np.array(yaw_err_deg)
    return {
        "n": len(pos),
        "pos_max_m": float(pos.max()) if len(pos) else float("nan"),
        "pos_median_m": float(np.median(pos)) if len(pos) else float("nan"),
        "pos_p99_m": float(np.percentile(pos, 99)) if len(pos) else float("nan"),
        "yaw_max_deg": float(yaw.max()) if len(yaw) else float("nan"),
        "yaw_median_deg": float(np.median(yaw)) if len(yaw) else float("nan"),
        "skipped": skipped,
        "worst": worst,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=None,
                        help="导出的 .xodr 路径，默认 data/maps/<地图名>.xodr")
    parser.add_argument("--step", type=float, default=2.0, help="验证时沿 s 的取样间隔（米）")
    parser.add_argument("--min-length", type=float, default=50.0, help="选址的最短道路长度（米）")
    parser.add_argument("--top", type=int, default=10, help="打印前几条选址结果")
    args = parser.parse_args()

    carla_map = connect_map(args.host, args.port)
    map_name = carla_map.name.split("/")[-1]  # "Carla/Maps/Town10HD_Opt" → "Town10HD_Opt"
    xodr_text = carla_map.to_opendrive()
    out = args.out or Path("data/maps") / f"{map_name}.xodr"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xodr_text, encoding="utf-8")
    print(f"地图 {map_name}：OpenDRIVE 已写入 {out}（{len(xodr_text) / 1e6:.2f} MB）")

    network = parse_opendrive(xodr_text)
    summary = network.summary()
    print("\n== 路网统计 ==")
    print(f"道路 {summary['num_roads']} 条（其中路口内 {summary['num_junction_roads']} 条），"
          f"路口 {summary['num_junctions']} 个，参考线总长 {summary['total_length_m']:.0f} m")
    print("几何类型（段数）:", summary["geometry_kinds"])
    print("车道类型（按车道段计）:", summary["lane_types"])

    sites = network.find_driving_sites(min_length_m=args.min_length)
    print(f"\n== 选址：非路口、长度 >= {args.min_length:.0f} m 的道路，共 {len(sites)} 条，前 {args.top} 条 ==")
    print(f"{'road':>5} {'长度/m':>8} {'限速 km/h':>9}  {'顺 s 车道':<12} {'逆 s 车道':<12} 几何")
    for site in sites[:args.top]:
        road = network.roads[site.road_id]
        kinds = "+".join(sorted({g.kind for g in road.geometries}))
        speed = f"{site.speed_limit_mps * 3.6:.0f}" if site.speed_limit_mps else "-"
        print(f"{site.road_id:>5} {site.length_m:>8.1f} {speed:>9}  "
              f"{str(site.lanes_with_s):<12} {str(site.lanes_against_s):<12} {kinds}")

    print(f"\n== 验证：与 CARLA get_waypoint_xodr 比较（每 {args.step} m 一个点）==")
    t0 = time.time()
    stats = validate(network, carla_map, step_m=args.step, edge_margin_m=0.05)
    print(f"比较了 {stats['n']} 个点（{time.time() - t0:.1f} s）")
    print(f"水平位置误差：最大 {stats['pos_max_m']:.6f} m，中位数 {stats['pos_median_m']:.6f} m，"
          f"P99 {stats['pos_p99_m']:.6f} m")
    print(f"朝向误差：最大 {stats['yaw_max_deg']:.6f}°，中位数 {stats['yaw_median_deg']:.6f}°")
    if stats["worst"]:
        err, rid, lid, s = stats["worst"]
        print(f"位置误差最大的点：road {rid} lane {lid} s={s:.2f} m，误差 {err:.6f} m")
    print("跳过:", stats["skipped"] or "无")


if __name__ == "__main__":
    main()
