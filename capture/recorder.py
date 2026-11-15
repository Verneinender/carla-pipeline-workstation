"""采集主循环：按一份配置生成一段带齐所有模态和真值的数据。

可复现的三条规则（都由实验确定，见 README 的 Findings）：

  1. 每次采集一个独立的进程。
     Traffic Manager 运行在客户端进程里。同一个进程里跑第二次采集时复用的是旧实例，
     它的内部状态和第一次不同，轨迹从第 5 帧就开始分叉。
  2. 开始时重新加载地图。
     不重新加载的话，世界里残留的状态（红绿灯相位等）会让车辆 15 秒后相差 0.3 米。
  3. 固定所有随机源：Python 的随机数、Traffic Manager、行人导航；蓝图列表先排序再抽取。

满足这三条时，同一个种子的两次采集里，所有车辆和行人在每一帧的位置完全相同。
渲染出的 RGB 图像并不逐比特相同（抗锯齿、粒子、植被摆动），差异的大小用
scripts/03_compare_runs.py 度量。

本文件是与 CARLA 打交道的部分，需要运行中的服务器。纯计算都在 labels.py / geometry.py 里。
"""
from __future__ import annotations

import datetime
import os
import queue
import random
import subprocess
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import carla
import cv2
import numpy as np

from . import geometry as geo
from .classes import CATEGORIES
from .config import CaptureConfig, Mount
from .dataset import SequenceWriter
from .decode import decode_instance
from .labels import apply_motion_velocity, build_labels, collect_actor_states, label_completeness
from .visualize import draw_labels
from .weather import make_weather, weather_to_dict

# 语义 LiDAR 每个点的内存布局：位置、入射角余弦、打到的 actor 编号、语义标签
LIDAR_DTYPE = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")])
# 地图里以"布景"形式存在的停放车辆所用的语义标签
STATIC_VEHICLE_LABELS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle")


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def mount_to_transform(mount: Mount) -> "carla.Transform":
    return carla.Transform(carla.Location(x=mount.x, y=mount.y, z=mount.z),
                           carla.Rotation(roll=mount.roll, pitch=mount.pitch, yaw=mount.yaw))


def mount_to_matrix(mount: Mount) -> np.ndarray:
    """安装位姿 → 4×4 矩阵（传感器坐标 → 自车坐标，CARLA 约定）。"""
    return geo.transform_matrix((mount.x, mount.y, mount.z), (mount.roll, mount.pitch, mount.yaw))


def wait_for_frame(q: "queue.Queue", frame: int, timeout_s: float = 20.0):
    """从传感器队列里取出帧号等于 frame 的那一份数据。

    传感器的回调在后台线程里把数据放进队列。world.tick() 返回只表示"仿真走完了这一步"，
    不表示"传感器数据已经送到"。所以这里阻塞等待；队列里若还留着更早帧的数据就丢掉。
    旧管线没有等，直接取"最近的一帧"，结果是相机和 LiDAR 可能不是同一帧，开头还丢了 2 帧。
    """
    while True:
        data = q.get(timeout=timeout_s)
        if data.frame == frame:
            return data


def _git_commit() -> Optional[str]:
    """当前代码的 git 提交号，写进 meta.json，方便日后查"这段数据是哪版代码生成的"。"""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------
# 世界、交通、传感器的搭建
# --------------------------------------------------------------------------
def setup_world(client: "carla.Client", cfg: CaptureConfig, tm_port: int):
    """重新加载地图，进入同步模式，设置天气和所有随机种子。

    顺序不能随意调换：必须先加载地图，再设置同步模式（加载地图会把设置重置），
    然后才创建 Traffic Manager —— 这正是复现性实验里验证过的顺序。
    """
    current = client.get_world().get_map().name
    # 无论当前是不是同一张地图，都要得到一个全新的世界
    world = client.reload_world() if current.endswith(cfg.map) else client.load_world(cfg.map)

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = cfg.fixed_delta_s
    world.apply_settings(settings)

    world.set_weather(make_weather(cfg.weather.preset, cfg.weather.overrides))

    traffic_manager = client.get_trafficmanager(tm_port)
    traffic_manager.set_synchronous_mode(True)          # Traffic Manager 也必须跟着 tick 走
    traffic_manager.set_random_device_seed(cfg.seed)
    world.set_pedestrians_seed(cfg.seed)
    return world, traffic_manager


def hide_static_vehicles(world) -> set:
    """关掉地图自带的"布景"停放车辆，返回它们的编号。

    这些车是地图的一部分，不是 actor：会被渲染出来，却没有可查询的位姿，留着就会漏标。
    """
    ids = set()
    for name in STATIC_VEHICLE_LABELS:
        for obj in world.get_environment_objects(getattr(carla.CityObjectLabel, name)):
            ids.add(obj.id)
    if ids:
        world.enable_environment_objects(ids, False)
    return ids


def spawn_traffic(world, cfg: CaptureConfig, traffic_manager, tm_port: int, rng: random.Random):
    """生成自车、背景车辆和行人。返回 (自车, 车辆列表, 行人列表, 行人控制器列表)。"""
    library = world.get_blueprint_library()
    # 先按名字排序再随机抽：蓝图库返回的顺序没有保证，不排序的话同一个种子可能抽到不同的车
    vehicle_bps = sorted(library.filter("vehicle.*"), key=lambda b: b.id)
    walker_bps = sorted(library.filter("walker.pedestrian.*"), key=lambda b: b.id)

    spawn_points = world.get_map().get_spawn_points()
    if cfg.ego.spawn_index is not None:
        ego_spawn = spawn_points.pop(cfg.ego.spawn_index % len(spawn_points))
        rng.shuffle(spawn_points)
    else:
        rng.shuffle(spawn_points)
        ego_spawn = spawn_points.pop(0)

    ego = world.spawn_actor(library.find(cfg.ego.blueprint), ego_spawn)
    ego.set_autopilot(True, tm_port)

    vehicles = []
    for spawn_point in spawn_points:
        if len(vehicles) >= cfg.traffic.vehicles:
            break
        actor = world.try_spawn_actor(rng.choice(vehicle_bps), spawn_point)   # 位置被占就返回 None
        if actor is not None:
            actor.set_autopilot(True, tm_port)
            vehicles.append(actor)
    # 让 Traffic Manager 按光照和天气自动开关车灯（夜间、雨雾天会开灯）
    for vehicle in [ego] + vehicles:
        traffic_manager.update_vehicle_lights(vehicle, True)

    walkers = []
    for _ in range(cfg.traffic.walkers * 4):             # 随机位置可能被占用，多试几次
        if len(walkers) >= cfg.traffic.walkers:
            break
        location = world.get_random_location_from_navigation()    # 人行道导航网格上的随机点
        if location is None:
            continue
        actor = world.try_spawn_actor(rng.choice(walker_bps), carla.Transform(location))
        if actor is not None:
            walkers.append(actor)
    world.tick()                                          # 行人先落到世界里，控制器才能挂上去
    controller_bp = library.find("controller.ai.walker")
    controllers = [world.spawn_actor(controller_bp, carla.Transform(), attach_to=w) for w in walkers]
    world.tick()
    for controller in controllers:
        controller.start()
        controller.go_to_location(world.get_random_location_from_navigation())
        controller.set_max_speed(1.2 + rng.random() * 0.6)        # 步行速度 1.2–1.8 米/秒
    return ego, vehicles, walkers, controllers


class SensorRig:
    """自车上的一组传感器：RGB、深度、实例分割三台相机（同一位姿），外加可选的语义 LiDAR。

    三台相机的安装位姿、分辨率、视场角完全相同，所以它们的像素一一对应：
    RGB 图上 (u, v) 处的物体，深度就是深度图 (u, v)，编号就是实例图 (u, v)。
    """

    def __init__(self, world, ego, cfg: CaptureConfig):
        self.sensors: List[Any] = []
        self.queues: Dict[str, "queue.Queue"] = {}
        camera_attrs = dict(image_size_x=cfg.camera.width, image_size_y=cfg.camera.height, fov=cfg.camera.fov_deg)
        camera_mount = mount_to_transform(cfg.camera.mount)
        self._add(world, ego, "rgb", "sensor.camera.rgb", camera_mount, camera_attrs)
        self._add(world, ego, "depth", "sensor.camera.depth", camera_mount, camera_attrs)
        self._add(world, ego, "instance", "sensor.camera.instance_segmentation", camera_mount, camera_attrs)
        if cfg.lidar.enabled:
            self._add(world, ego, "lidar", "sensor.lidar.ray_cast_semantic", mount_to_transform(cfg.lidar.mount), dict(
                channels=cfg.lidar.channels, points_per_second=cfg.lidar.points_per_second,
                rotation_frequency=cfg.fps,                # 每个仿真步正好转一圈，一帧就是一次完整扫描
                range=cfg.lidar.range_m, upper_fov=cfg.lidar.upper_fov_deg, lower_fov=cfg.lidar.lower_fov_deg))

    def _add(self, world, ego, name: str, blueprint_name: str, mount, attributes: dict) -> None:
        blueprint = world.get_blueprint_library().find(blueprint_name)
        for key, value in attributes.items():
            blueprint.set_attribute(key, str(value))
        sensor = world.spawn_actor(blueprint, mount, attach_to=ego)
        q: "queue.Queue" = queue.Queue()
        sensor.listen(q.put)                               # 回调只做一件事：把数据放进队列
        self.sensors.append(sensor)
        self.queues[name] = q

    def drain(self) -> None:
        """丢掉队列里已有的数据（预热期间产生的）。"""
        for q in self.queues.values():
            while not q.empty():
                q.get_nowait()

    def collect(self, frame: int) -> Dict[str, Any]:
        """取齐这一帧所有传感器的数据。"""
        return {name: wait_for_frame(q, frame) for name, q in self.queues.items()}


def _image_array(image) -> np.ndarray:
    """CARLA 的图像对象 → H×W×4 的 uint8 数组（通道顺序 B、G、R、A）。不复制内存。"""
    return np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)


def _lidar_arrays(measurement) -> Dict[str, np.ndarray]:
    """语义 LiDAR 的原始字节 → 几个数组。坐标转成右手系（y 取反），与 3D 框的约定一致。"""
    raw = np.frombuffer(measurement.raw_data, LIDAR_DTYPE)
    xyz = np.stack([raw["x"], -raw["y"], raw["z"]], axis=1).astype(np.float32)
    return dict(xyz=xyz, cos=raw["cos"].astype(np.float32),
                actor_id=raw["idx"].astype(np.uint32), tag=raw["tag"].astype(np.uint8))


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def run_capture(cfg: CaptureConfig, out_dir: str, host: str = "127.0.0.1", port: int = 2000,
                tm_port: int = 8000, log=print) -> Dict[str, Any]:
    """执行一次采集，返回写进 meta.json 的汇总信息。"""
    cfg.validate()
    rng = random.Random(cfg.seed)
    client = carla.Client(host, port)
    client.set_timeout(60.0)                               # 加载地图可能要十几秒

    world, traffic_manager = setup_world(client, cfg, tm_port)
    k = geo.intrinsics(cfg.camera.width, cfg.camera.height, cfg.camera.fov_deg)
    writer = SequenceWriter(out_dir, with_lidar=cfg.lidar.enabled)
    rig: Optional[SensorRig] = None
    ego, vehicles, walkers, controllers, hidden = None, [], [], [], set()
    preview = None
    try:
        if cfg.hide_static_vehicles:
            hidden = hide_static_vehicles(world)
        ego, vehicles, walkers, controllers = spawn_traffic(world, cfg, traffic_manager, tm_port, rng)
        rig = SensorRig(world, ego, cfg)
        # track_id：跨运行稳定的目标编号，按生成顺序给：自车是 0，车辆从 1 开始，行人接在车辆后面。
        # 为什么不直接用 CARLA 的 actor id：服务器里的 actor id 一直累加，重新加载地图也不归零，
        # 所以同一个种子的两次采集里，同一辆车的 actor id 并不相同（实测一次是 1184，下一次是 1332）。
        # 而生成顺序由种子决定，是确定的。有了 track_id，才能把晴天和雨天里的同一辆车对应起来。
        track_ids = {actor.id: i for i, actor in enumerate([ego] + vehicles + walkers)}
        log(f"地图 {world.get_map().name}｜天气 {cfg.weather.preset}｜车辆 {len(vehicles)}｜行人 {len(walkers)}｜"
            f"隐藏静态车辆 {len(hidden)}")

        meta: Dict[str, Any] = dict(
            name=cfg.name,
            created=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            code_commit=_git_commit(),
            config=cfg.to_dict(),
            carla=dict(client=client.get_client_version(), server=client.get_server_version()),
            map=world.get_map().name,
            weather=weather_to_dict(world.get_weather()),   # 实际生效的每一个数值，而不只是预设名
            fixed_delta_s=cfg.fixed_delta_s,
            camera=dict(width=cfg.camera.width, height=cfg.camera.height, fov_deg=cfg.camera.fov_deg,
                        intrinsics=k.tolist(), sensor_to_ego=mount_to_matrix(cfg.camera.mount).tolist()),
            lidar=dict(enabled=cfg.lidar.enabled, sensor_to_ego=mount_to_matrix(cfg.lidar.mount).tolist()),
            categories=list(CATEGORIES),
            spawned=dict(vehicles=len(vehicles), walkers=len(walkers), static_vehicles_hidden=len(hidden)),
            actors=[dict(track_id=track_ids[a.id], actor_id=a.id, type_id=a.type_id)
                    for a in [ego] + vehicles + walkers],
        )
        writer.write_meta(meta)                            # 先写一份：即使中途出错，已有的帧也读得出来

        # ---- 预热 ---------------------------------------------------------
        # 车辆生成时悬在地面上方一点，需要几帧落地；Traffic Manager 也需要时间让车起步。
        previous_positions: Dict[int, np.ndarray] = {}
        for _ in range(cfg.warmup_frames):
            world.tick()
        # 预热的最后记一次位置，这样正式的第 0 帧就能算出速度
        snapshot = world.get_snapshot()
        states = collect_actor_states(world, snapshot, exclude_ids=[ego.id], pedestrian_pose_boxes=False)
        previous_positions = apply_motion_velocity(states, previous_positions, cfg.fixed_delta_s)
        rig.drain()

        if cfg.save_preview:
            preview = cv2.VideoWriter(os.path.join(out_dir, "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                      cfg.fps, (cfg.camera.width, cfg.camera.height))

        known_ids = [a.id for a in vehicles + walkers]
        visible_by_category: Counter = Counter()
        pixels: Counter = Counter()

        # ---- 采集 ---------------------------------------------------------
        for index in range(cfg.num_frames):
            sim_frame = world.tick()                       # 仿真前进一步，返回这一步的帧号
            snapshot = world.get_snapshot()
            data = rig.collect(sim_frame)                  # 阻塞，直到所有传感器这一帧的数据到齐

            rgb = _image_array(data["rgb"])
            depth = _image_array(data["depth"])
            instance = _image_array(data["instance"])
            tag_img, id_img = decode_instance(instance)
            lidar = _lidar_arrays(data["lidar"]) if "lidar" in data else None

            # 相机位姿取自图像自带的 transform：就是这一帧成像时相机在世界里的位姿
            camera_world = np.array(data["rgb"].transform.get_matrix())
            ego_world = np.array(snapshot.find(ego.id).get_transform().get_matrix())
            states = collect_actor_states(world, snapshot, exclude_ids=[ego.id],
                                          around=ego_world[:3, 3], radius_m=cfg.max_label_distance_m + 10.0)
            previous_positions.update(apply_motion_velocity(states, previous_positions, cfg.fixed_delta_s))
            labels = build_labels(states, ego_world, camera_world, k, cfg.camera.width, cfg.camera.height,
                                  tag_img=tag_img, id_img=id_img,
                                  lidar_obj_idx=None if lidar is None else lidar["actor_id"],
                                  max_distance_m=cfg.max_label_distance_m)
            for label in labels:
                label["track_id"] = track_ids[label["id"]]   # id 是本次运行的 actor id，track_id 跨运行稳定

            record = dict(
                frame=index,
                time_s=index * cfg.fixed_delta_s,          # 从第 0 帧算起的仿真时间
                sim_frame=sim_frame,                       # 服务器的全局帧号（两次运行会不同，只用于调试）
                ego_world=ego_world.tolist(),
                camera_world=camera_world.tolist(),
                lidar_world=None if "lidar" not in data else np.array(data["lidar"].transform.get_matrix()).tolist(),
                labels=labels,
            )
            writer.write_frame(index, rgb, depth, instance, record, lidar)

            pixels.update(label_completeness(labels, tag_img, id_img, ego.id, known_actor_ids=known_ids))
            visible_by_category.update(d["category"] for d in labels if d["visible_px"])
            if preview is not None:
                preview.write(draw_labels(rgb, labels, camera_world, ego_world, k))
            if (index + 1) % 50 == 0:
                log(f"  已保存 {index + 1} / {cfg.num_frames} 帧")

        dynamic_px = max(1, pixels["labeled"] + pixels["ego"] + pixels["unlabeled"])
        meta["frames"] = cfg.num_frames
        meta["stats"] = dict(
            visible_labels_by_category={c: visible_by_category.get(c, 0) for c in CATEGORIES},
            dynamic_pixels=dict(pixels),
            unlabeled_out_of_range_fraction=pixels["unlabeled_out_of_range"] / dynamic_px,
            unlabeled_non_actor_fraction=pixels["unlabeled_non_actor"] / dynamic_px,
        )
        writer.write_meta(meta)
        return meta
    finally:
        # 清理顺序有讲究（步骤 2 里踩过的坑）：
        #   停传感器和行人控制器 → 把车辆从 Traffic Manager 注销 → 批量销毁 → tick 一步让销毁生效
        #   → 最后才退出同步模式。否则 Traffic Manager 的后台线程会去操作已销毁的车，程序在退出时崩溃。
        if preview is not None:
            preview.release()
        sensors = rig.sensors if rig is not None else []
        all_vehicles = vehicles + ([ego] if ego is not None else [])
        for sensor in sensors:
            sensor.stop()
        for controller in controllers:
            controller.stop()
        for vehicle in all_vehicles:
            vehicle.set_autopilot(False, tm_port)
        world.tick()
        client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in sensors + controllers + walkers + all_vehicles])
        world.tick()
        if hidden:
            world.enable_environment_objects(hidden, True)
        traffic_manager.set_synchronous_mode(False)
        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)                     # 把服务器交还成普通的异步模式
