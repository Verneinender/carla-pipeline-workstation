#!/usr/bin/env python3
"""步骤 2 的演示：在 CARLA 里跑一段有车有行人的交通，逐帧生成精确真值并画出来。

用法（先启动 CARLA 服务器）：
    conda activate carla
    python scripts/02_gt_demo.py --frames 300 --out data/gt_demo

输出：
    overlay.mp4     RGB 画面 + 3D 线框（彩色）+ 可见 2D 框（白色）
    labels.jsonl    每帧一行的真值
    summary.json    统计：类别计数、标注完整性、3D 框与分割图的对齐程度
    sample_*.png    几张样例帧

这个脚本是一条"单遍"采集：边仿真边出真值。步骤 3 会把它扩展成正式的采集程序。
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import random
from collections import Counter

import carla
import cv2
import numpy as np

from capture import geometry as geo
from capture.classes import CATEGORIES, DYNAMIC_TAGS
from capture.decode import decode_instance
from capture.labels import apply_motion_velocity, build_labels, collect_actor_states, label_completeness

WIDTH, HEIGHT, FOV = 960, 540, 90.0
CAMERA_MOUNT = carla.Transform(carla.Location(x=1.5, z=2.2))   # 相对自车：前 1.5 m、高 2.2 m
LIDAR_MOUNT = carla.Transform(carla.Location(x=0.0, z=2.0))
COLORS = {  # BGR
    "car": (0, 200, 0), "truck": (0, 140, 255), "bus": (0, 80, 255),
    "motorcycle": (255, 0, 255), "bicycle": (255, 200, 0), "pedestrian": (0, 0, 255),
}
# 地图里以"布景"形式存在的停放车辆所用的语义标签
STATIC_VEHICLE_LABELS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle")
LIDAR_DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")])


def wait_for_frame(q: "queue.Queue", frame: int, timeout: float = 10.0):
    """从传感器队列里取出帧号等于 frame 的那一份数据。

    传感器回调在别的线程里把数据放进队列。world.tick() 返回时数据不一定已经到了，
    所以这里阻塞等待；队列里若还留着更早帧的数据就丢掉。这是最简单的严格同步做法。
    """
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data


def spawn_sensor(world, blueprint_name: str, mount: carla.Transform, parent, attributes: dict):
    bp = world.get_blueprint_library().find(blueprint_name)
    for key, value in attributes.items():
        bp.set_attribute(key, str(value))
    sensor = world.spawn_actor(bp, mount, attach_to=parent)
    q: "queue.Queue" = queue.Queue()
    sensor.listen(q.put)
    return sensor, q


def spawn_vehicles(world, tm_port: int, spawn_points, count: int, rng: random.Random):
    blueprints = [b for b in world.get_blueprint_library().filter("vehicle.*")]
    vehicles = []
    for sp in spawn_points:
        if len(vehicles) >= count:
            break
        actor = world.try_spawn_actor(rng.choice(blueprints), sp)
        if actor is not None:
            actor.set_autopilot(True, tm_port)
            vehicles.append(actor)
    return vehicles


def spawn_walkers(world, count: int, rng: random.Random):
    """生成行人。每个行人需要一个 AI 控制器 actor 来驱动它沿人行道走。"""
    library = world.get_blueprint_library()
    blueprints = list(library.filter("walker.pedestrian.*"))
    walkers = []
    for _ in range(count * 4):          # 随机位置可能被占用，多试几次
        if len(walkers) >= count:
            break
        location = world.get_random_location_from_navigation()   # 人行道导航网格上的随机点
        if location is None:
            continue
        actor = world.try_spawn_actor(rng.choice(blueprints), carla.Transform(location))
        if actor is not None:
            walkers.append(actor)
    world.tick()                         # 让行人先落到世界里，控制器才能挂上去
    controller_bp = library.find("controller.ai.walker")
    controllers = [world.spawn_actor(controller_bp, carla.Transform(), attach_to=w) for w in walkers]
    world.tick()
    for controller in controllers:
        controller.start()
        controller.go_to_location(world.get_random_location_from_navigation())
        controller.set_max_speed(1.2 + rng.random() * 0.6)        # 步行速度 1.2–1.8 m/s
    return walkers, controllers


def hide_static_vehicles(world) -> set:
    """关掉地图自带的"布景"停放车辆，返回它们的编号（结束时用来恢复）。

    这些车是地图的一部分，不是 actor：会被渲染出来，却没有可查询的位姿。
    留着它们，图像里就有一批没有标注的车。这里选择把它们隐藏掉，
    保证画面里每一辆车都有真值；需要停放车辆的场景以后用 actor 来摆。
    """
    ids = set()
    for name in STATIC_VEHICLE_LABELS:
        for obj in world.get_environment_objects(getattr(carla.CityObjectLabel, name)):
            ids.add(obj.id)
    if ids:
        world.enable_environment_objects(ids, False)
    return ids


def draw_overlay(bgr: np.ndarray, labels, camera_world: np.ndarray, ego_world: np.ndarray, k: np.ndarray) -> np.ndarray:
    """画 3D 线框和可见 2D 框。线框由保存下来的 box3d 重新计算，顺便检验了保存的数据自洽。"""
    img = bgr.copy()
    for d in labels:
        if d["bbox_clipped"] is None or not d["visible_px"]:
            continue
        color = COLORS[d["category"]]
        box = d["box3d"]
        # 右手自车系 → CARLA 自车系（y、yaw 取反回去）→ 世界 → 相机
        cx, cy, cz = box["center"]
        box_to_ego = geo.transform_matrix((cx, -cy, cz), (0.0, 0.0, -np.degrees(box["yaw"])))
        corners_world = geo.apply_transform(ego_world @ box_to_ego, geo.box_corners(np.array(box["size"]) / 2.0))
        corners_cv = geo.world_to_camera_cv(corners_world, camera_world)
        for p, q in geo.box_edges_image(corners_cv, k):
            cv2.line(img, (int(round(p[0])), int(round(p[1]))), (int(round(q[0])), int(round(q[1]))), color, 1, cv2.LINE_AA)
        if d["bbox_visible"] is not None:
            x1, y1, x2, y2 = (int(v) for v in d["bbox_visible"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
            cv2.putText(img, f'{d["category"]} {d["distance"]:.0f}m', (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--vehicles", type=int, default=40)
    ap.add_argument("--walkers", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-distance", type=float, default=80.0)
    ap.add_argument("--keep-static-vehicles", action="store_true", help="不隐藏地图自带的停放车辆（会产生漏标）")
    ap.add_argument("--out", default="data/gt_demo")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    world = client.get_world()
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    traffic_manager = client.get_trafficmanager(args.tm_port)
    traffic_manager.set_synchronous_mode(True)
    traffic_manager.set_random_device_seed(args.seed)
    world.set_pedestrians_seed(args.seed)

    k = geo.intrinsics(WIDTH, HEIGHT, FOV)
    sensors, vehicles, walkers, controllers, hidden = [], [], [], [], set()
    writer = None
    try:
        if not args.keep_static_vehicles:
            hidden = hide_static_vehicles(world)
            print(f"已隐藏地图自带的静态车辆: {len(hidden)} 个")

        spawn_points = world.get_map().get_spawn_points()
        rng.shuffle(spawn_points)
        ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"), spawn_points[0])
        ego.set_autopilot(True, args.tm_port)
        vehicles = spawn_vehicles(world, args.tm_port, spawn_points[1:], args.vehicles, rng)
        walkers, controllers = spawn_walkers(world, args.walkers, rng)
        print(f"自车 id={ego.id}；车辆 {len(vehicles)}；行人 {len(walkers)}")

        camera_attrs = dict(image_size_x=WIDTH, image_size_y=HEIGHT, fov=FOV)
        rgb, q_rgb = spawn_sensor(world, "sensor.camera.rgb", CAMERA_MOUNT, ego, camera_attrs)
        inst, q_inst = spawn_sensor(world, "sensor.camera.instance_segmentation", CAMERA_MOUNT, ego, camera_attrs)
        lidar, q_lidar = spawn_sensor(world, "sensor.lidar.ray_cast_semantic", LIDAR_MOUNT, ego, dict(
            channels=64, points_per_second=1_200_000, rotation_frequency=20, range=args.max_distance,
            upper_fov=10.0, lower_fov=-30.0))
        sensors = [rgb, inst, lidar]

        for _ in range(40):                      # 预热 2 秒：让车辆落地、起步，传感器开始出数据
            world.tick()
        for q in (q_rgb, q_inst, q_lidar):       # 清掉预热期间的数据
            while not q.empty():
                q.get_nowait()

        writer = cv2.VideoWriter(os.path.join(args.out, "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (WIDTH, HEIGHT))
        labels_file = open(os.path.join(args.out, "labels.jsonl"), "w", encoding="utf-8")
        class_counts: Counter = Counter()
        completeness = Counter()
        unlabeled_far, unlabeled_other = 0, Counter()
        containment = {c: [] for c in CATEGORIES}
        car_lengths, pedestrian_speeds, extents_seen = [], [], {}
        sample_frames = {args.frames // 4, args.frames // 2, 3 * args.frames // 4}
        spawned_ids = np.array([a.id & 0xFFFF for a in vehicles + walkers], dtype=np.int32)
        previous_positions: dict = {}
        dt = settings.fixed_delta_seconds

        for i in range(args.frames):
            frame = world.tick()
            snapshot = world.get_snapshot()
            rgb_data = wait_for_frame(q_rgb, frame)
            inst_data = wait_for_frame(q_inst, frame)
            lidar_data = wait_for_frame(q_lidar, frame)

            bgr = np.frombuffer(rgb_data.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]
            tag_img, id_img = decode_instance(np.frombuffer(inst_data.raw_data, np.uint8).reshape(HEIGHT, WIDTH, 4))
            lidar_idx = np.frombuffer(lidar_data.raw_data, LIDAR_DTYPE)["idx"]

            # 相机位姿取自图像本身携带的 transform：它就是这一帧曝光时相机在世界里的位姿
            camera_world = np.array(rgb_data.transform.get_matrix())
            ego_world = np.array(snapshot.find(ego.id).get_transform().get_matrix())
            states = collect_actor_states(world, snapshot, exclude_ids=[ego.id],
                                          around=ego_world[:3, 3], radius_m=args.max_distance + 10.0)
            previous_positions = apply_motion_velocity(states, previous_positions, dt)
            labels = build_labels(states, ego_world, camera_world, k, WIDTH, HEIGHT,
                                  tag_img=tag_img, id_img=id_img, lidar_obj_idx=lidar_idx,
                                  max_distance_m=args.max_distance)

            # ---- 统计 ------------------------------------------------------
            completeness.update(label_completeness(labels, tag_img, id_img, ego.id))
            dynamic = np.isin(tag_img, DYNAMIC_TAGS)
            # 没有标注的像素属于谁：超出距离上限的 actor，还是根本不是 actor 的东西
            labeled_ids = np.array([d["id"] & 0xFFFF for d in labels] + [ego.id & 0xFFFF], dtype=np.int32)
            stray = dynamic & ~np.isin(id_img, labeled_ids)
            if stray.any():
                is_far_actor = np.isin(id_img[stray], spawned_ids)
                unlabeled_far += int(is_far_actor.sum())
                for t, n in zip(*np.unique(tag_img[stray][~is_far_actor], return_counts=True)):
                    unlabeled_other[int(t)] += int(n)
            for d in labels:
                extents_seen[d["type_id"]] = d["box3d"]["size"]
                if not d["visible_px"]:
                    continue
                class_counts[d["category"]] += 1
                if d["category"] == "car":
                    car_lengths.append(d["box3d"]["size"][0])
                if d["category"] == "pedestrian" and i > 0:
                    pedestrian_speeds.append(d["speed"])
                if d["visible_px"] >= 50 and d["bbox_amodal"] is not None:
                    # 对齐检查：这个目标的可见像素里，有多少落在它的 3D 框投影之内
                    x1, y1, x2, y2 = d["bbox_amodal"]
                    vs, us = np.nonzero((id_img == (d["id"] & 0xFFFF)) & dynamic)
                    inside = (us + 0.5 >= x1) & (us + 0.5 <= x2) & (vs + 0.5 >= y1) & (vs + 0.5 <= y2)
                    containment[d["category"]].append(float(inside.mean()))

            labels_file.write(json.dumps(dict(frame=i, sim_frame=frame, sim_time=snapshot.timestamp.elapsed_seconds,
                                              labels=labels)) + "\n")
            overlay = draw_overlay(bgr, labels, camera_world, ego_world, k)
            cv2.putText(overlay, f"frame {i:04d}  labels in view: {sum(1 for d in labels if d['visible_px'])}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            writer.write(overlay)
            if i in sample_frames:
                cv2.imwrite(os.path.join(args.out, f"sample_{i:04d}.png"), overlay)

        labels_file.close()
        total_px = sum(completeness.values())
        zero_extent = {t: s for t, s in extents_seen.items() if min(s) < 0.1}
        summary = dict(
            frames=args.frames, seed=args.seed, vehicles=len(vehicles), walkers=len(walkers),
            static_vehicles_hidden=len(hidden),
            visible_labels_by_category={c: class_counts.get(c, 0) for c in CATEGORIES},
            dynamic_pixels=dict(completeness),
            unlabeled_pixel_fraction=completeness["unlabeled"] / max(1, total_px),
            unlabeled_pixels_from_actors_beyond_max_distance=unlabeled_far,
            unlabeled_pixels_not_from_any_actor_by_tag=dict(unlabeled_other),
            # 对齐程度：每类目标的可见像素落在其 3D 框投影内的比例
            containment_by_category={
                c: dict(objects=len(v), mean=float(np.mean(v)), p05=float(np.percentile(v, 5)),
                        share_below_95pct=float((np.array(v) < 0.95).mean()))
                for c, v in containment.items() if v},
            car_length_m=dict(count=len(car_lengths), min=float(min(car_lengths)), median=float(np.median(car_lengths))),
            pedestrian_speed_mps=dict(count=len(pedestrian_speeds), median=float(np.median(pedestrian_speeds))) if pedestrian_speeds else None,
            blueprints_with_degenerate_bbox=zero_extent,
        )
        with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if writer is not None:
            writer.release()
        # 清理顺序有讲究：
        #   1. 先让传感器和行人控制器停止工作；
        #   2. 把车辆从 Traffic Manager 里注销（关掉自动驾驶），否则它的后台线程
        #      还会去操作已经销毁的车，导致程序在退出时崩溃；
        #   3. 一次性销毁所有 actor，再 tick 一步让服务器真正执行；
        #   4. 最后才退出同步模式。
        all_vehicles = vehicles + ([ego] if "ego" in locals() else [])
        for s in sensors:
            s.stop()
        for c in controllers:
            c.stop()
        for v in all_vehicles:
            v.set_autopilot(False, args.tm_port)
        world.tick()
        client.apply_batch_sync([carla.command.DestroyActor(a.id)
                                 for a in sensors + controllers + walkers + all_vehicles])
        world.tick()
        if hidden:
            world.enable_environment_objects(hidden, True)
        traffic_manager.set_synchronous_mode(False)
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
