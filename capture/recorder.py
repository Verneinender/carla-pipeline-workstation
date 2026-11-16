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

两种交通来源（由配置的 scenario.xosc 是否为空决定）：
  随机交通：Traffic Manager 控制的车辆和 AI 行人，由 seed 决定（原来的路径，行为不变）。
  场景：    OpenSCENARIO（.xosc）脚本化场景，由 ScenarioRunner 的行为树控制（见 scenario.py）。
两条路径共用世界搭建、传感器、真值计算和写盘，只在"谁生成并控制交通"上不同。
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
from .quality import QualityTracker, check_frame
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
def _scenario_meta(session, xosc_path: str) -> Dict[str, Any]:
    """meta.json 里的 scenario 字段（end_frame / end_reason 在采集结束后补上）。"""
    from .scenario import load_sidecar, sha256_file
    sidecar = load_sidecar(xosc_path) or {}
    return dict(
        xosc=os.path.basename(xosc_path),
        xosc_sha256=sha256_file(xosc_path),
        # name / params 来自场景生成器写的同名 .json 旁注文件；手写的 .xosc 没有旁注，就是 None
        name=sidecar.get("name"),
        params=sidecar.get("params"),
        # 选址（道路、车道、起点 s）：一致性检查要用它来预测事件时刻；换了道路的数据必须自己带着选址
        site=sidecar.get("site"),
        entities=[dict(role=role, track_id=session.track_ids_by_role[role], actor_id=a.id, type_id=a.type_id)
                  for role, a in session.entities],
        end_frame=None,
        end_reason=None,
    )


def run_capture(cfg: CaptureConfig, out_dir: str, host: str = "127.0.0.1", port: int = 2000,
                tm_port: int = 8000, log=print) -> Dict[str, Any]:
    """执行一次采集，返回写进 meta.json 的汇总信息。"""
    cfg.validate()
    session = None                                         # 场景模式下的 ScenarioSession
    xosc_path = None
    if cfg.scenario.enabled:
        # 场景模式的准备工作都放在连接服务器之前：.xosc 有问题、地图不一致、SR 没装，
        # 都在动服务器之前报出来，不会留下一个加载到一半的世界。
        from .scenario import ScenarioSession, check_map, seed_random_sources
        xosc_path = os.path.abspath(cfg.scenario.xosc)    # 相对路径相对于当前工作目录
        session = ScenarioSession(xosc_path)               # 只解析文件（纯 Python），还不碰服务器
        check_map(cfg.map, session.summary.map_name)
        seed_random_sources(cfg.seed)                      # 第 1 步：固定 SR 和 agents 用的随机源
        if session.summary.init_environment_actions:
            log("注意：.xosc 的 Init 里有 EnvironmentAction；其中的天气被忽略（天气由配置决定），路面摩擦照常生效")
    rng = random.Random(cfg.seed)
    client = carla.Client(host, port)
    client.set_timeout(60.0)                               # 加载地图可能要十几秒

    world, traffic_manager = setup_world(client, cfg, tm_port)   # 第 2 步（场景模式）：世界由我们搭
    k = geo.intrinsics(cfg.camera.width, cfg.camera.height, cfg.camera.fov_deg)
    writer = SequenceWriter(out_dir, with_lidar=cfg.lidar.enabled)
    rig: Optional[SensorRig] = None
    ego, vehicles, walkers, controllers, hidden = None, [], [], [], set()
    roles: Dict[int, Optional[str]] = {}                   # actor id → 场景实体名（随机交通模式下为空）
    preview = None
    try:
        if cfg.hide_static_vehicles:
            hidden = hide_static_vehicles(world)
        if session is None:
            ego, vehicles, walkers, controllers = spawn_traffic(world, cfg, traffic_manager, tm_port, rng)
            rig = SensorRig(world, ego, cfg)
            # track_id：跨运行稳定的目标编号，按生成顺序给：自车是 0，车辆从 1 开始，行人接在车辆后面。
            # 为什么不直接用 CARLA 的 actor id：服务器里的 actor id 一直累加，重新加载地图也不归零，
            # 所以同一个种子的两次采集里，同一辆车的 actor id 并不相同（实测一次是 1184，下一次是 1332）。
            # 而生成顺序由种子决定，是确定的。有了 track_id，才能把晴天和雨天里的同一辆车对应起来。
            track_ids = {actor.id: i for i, actor in enumerate([ego] + vehicles + walkers)}
            all_actors = [ego] + vehicles + walkers
        else:
            # 第 3–6 步：SR 解析 .xosc、生成自车和其余实体、建行为树
            ego = session.start(client, world, tm_port)
            rig = SensorRig(world, ego, cfg)
            # 场景模式的 track_id：自车 0，其余按 .xosc 里 Entities 的声明顺序 1、2 ……
            # （见 scenario.assign_track_ids）。actor 和实体名靠 role_name 属性对应。
            track_ids = {a.id: session.track_ids_by_role[role] for role, a in session.entities}
            roles = {a.id: role for role, a in session.entities}
            all_actors = [a for _, a in session.entities]
            vehicles = [a for a in all_actors if a.id != ego.id and a.type_id.startswith("vehicle.")]
            walkers = [a for a in all_actors if a.type_id.startswith("walker.")]
        log(f"地图 {world.get_map().name}｜天气 {cfg.weather.preset}｜车辆 {len(vehicles)}｜行人 {len(walkers)}｜"
            f"隐藏静态车辆 {len(hidden)}" + ("" if session is None else
                                          f"｜场景 {os.path.basename(xosc_path)}：{list(roles.values())}"))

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
            actors=[dict(track_id=track_ids[a.id], actor_id=a.id, type_id=a.type_id, role=roles.get(a.id))
                    for a in all_actors],
            # 随机交通模式下为 None；场景模式下记录用的是哪个 .xosc（文件名 + 内容哈希）、实体与 track_id 的对应
            scenario=None if session is None else _scenario_meta(session, xosc_path),
        )
        writer.write_meta(meta)                            # 先写一份：即使中途出错，已有的帧也读得出来

        # ---- 预热 ---------------------------------------------------------
        # 车辆生成时悬在地面上方一点，需要几帧落地；Traffic Manager 也需要时间让车起步。
        # 场景模式不预热：场景的时间线（"第 3 秒刹车"）从建好那一刻算起，预热会把开头吃掉。
        # 只 tick 一次让刚生成的传感器就位，这一步不计入场景时间（场景时钟在 begin() 才归零）。
        previous_positions: Dict[int, np.ndarray] = {}
        for _ in range(cfg.warmup_frames if session is None else 1):
            world.tick()
        # 预热的最后记一次位置，这样正式的第 0 帧就能算出速度
        snapshot = world.get_snapshot()
        states = collect_actor_states(world, snapshot, exclude_ids=[ego.id], pedestrian_pose_boxes=False)
        previous_positions = apply_motion_velocity(states, previous_positions, cfg.fixed_delta_s)
        rig.drain()

        if cfg.save_preview:
            preview = cv2.VideoWriter(os.path.join(out_dir, "preview.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                      cfg.fps, (cfg.camera.width, cfg.camera.height))

        known_ids = [a.id for a in all_actors if a.id != ego.id]
        visible_by_category: Counter = Counter()
        pixels: Counter = Counter()
        frames_saved = 0
        # 渲染损坏检测（capture/quality.py）：只读 RGB、只做统计，不影响任何已有数据
        quality = QualityTracker()
        previous_rgb: Optional[np.ndarray] = None
        end_frame: Optional[int] = None                    # 场景结束（行为树不再是 RUNNING）的帧号
        if session is not None:
            session.begin()                                # 第 7 步：场景时钟归零，下一次 tick 后 = 一个步长

        # ---- 采集 ---------------------------------------------------------
        # num_frames 是上限。场景模式下场景提前结束时，再录 extra_frames_after_end 帧就停。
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
                if label["id"] not in track_ids:
                    # 不应发生：随机交通模式下所有 actor 都是我们生成的；场景模式下只有 .xosc 声明的实体
                    raise RuntimeError(f"出现了一个不在已知 actor 列表里的目标：{label['type_id']}（id {label['id']}）")
                label["track_id"] = track_ids[label["id"]]   # id 是本次运行的 actor id，track_id 跨运行稳定
                label["role"] = roles.get(label["id"])       # 场景实体名；随机交通模式下为 None

            # ---- 场景：推进行为树（第 8 步的后半） ----
            # 放在"这一帧的数据全部读完之后"调用，原因：
            #   - 本帧的图像、快照、行人骨骼都是 world.tick() 那一刻的状态；行为树在 tick_once 里
            #     可能 set_transform（Init 的 TeleportAction）或改控制量。控制量下一次 tick 才生效，
            #     但 set_transform 是立即的，而行人骨骼（get_bones）是实时查询而非快照，
            #     先推进行为树就可能让骨骼和快照来自不同的状态。读完再推进就排除了这种可能。
            #   - 对场景本身没有影响：我们的读取都是只读的，SR 看到的仍是 tick 之后的同一个状态，
            #     它发出的命令也照样在下一次 world.tick() 生效——与可行性实验的顺序等价。
            # 记录的 scenario_status 因此是"按本帧状态判断之后"的结果：第一次不是 RUNNING 的那一帧，
            # 就是 StopTrigger 条件在本帧状态上成立的那一帧。
            scenario_status = None
            if session is not None:
                scenario_status = session.tick(snapshot)
                if end_frame is None and scenario_status != "RUNNING":
                    end_frame = index
                    log(f"  场景在第 {index} 帧结束（场景时间 {session.scenario_time_s:.2f} 秒，状态 {scenario_status}）")

            record = dict(
                frame=index,
                time_s=index * cfg.fixed_delta_s,          # 从第 0 帧算起的仿真时间
                sim_frame=sim_frame,                       # 服务器的全局帧号（两次运行会不同，只用于调试）
                ego_world=ego_world.tolist(),
                camera_world=camera_world.tolist(),
                lidar_world=None if "lidar" not in data else np.array(data["lidar"].transform.get_matrix()).tolist(),
                scenario_status=scenario_status,           # 行为树状态：RUNNING / SUCCESS / FAILURE；随机交通为 None
                labels=labels,
            )
            writer.write_frame(index, rgb, depth, instance, record, lidar)
            frames_saved = index + 1
            # 复制一份：rgb 是 CARLA 图像缓冲区上的视图，下一帧要拿它算"与前一帧的差"
            quality.add(index, check_frame(rgb[..., :3], previous_rgb))
            previous_rgb = rgb[..., :3].copy()

            pixels.update(label_completeness(labels, tag_img, id_img, ego.id, known_actor_ids=known_ids))
            visible_by_category.update(d["category"] for d in labels if d["visible_px"])
            if preview is not None:
                preview.write(draw_labels(rgb, labels, camera_world, ego_world, k))
            if (index + 1) % 50 == 0:
                log(f"  已保存 {index + 1} / {cfg.num_frames} 帧")
            if end_frame is not None and index >= end_frame + cfg.scenario.extra_frames_after_end:
                break

        dynamic_px = max(1, pixels["labeled"] + pixels["ego"] + pixels["unlabeled"])
        meta["frames"] = frames_saved                      # 实际保存的帧数（场景提前结束时少于 num_frames）
        if session is not None:
            meta["scenario"]["end_frame"] = end_frame
            meta["scenario"]["end_reason"] = "scenario_finished" if end_frame is not None else "duration_limit"
        meta["stats"] = dict(
            visible_labels_by_category={c: visible_by_category.get(c, 0) for c in CATEGORIES},
            dynamic_pixels=dict(pixels),
            unlabeled_out_of_range_fraction=pixels["unlabeled_out_of_range"] / dynamic_px,
            unlabeled_non_actor_fraction=pixels["unlabeled_non_actor"] / dynamic_px,
            image_quality=quality.summary(),               # 新增的可选统计；旧数据没有这个键
        )
        writer.write_meta(meta)
        if quality.corrupted_frames:
            # 只警告不报错：数据照常保存，由使用者决定是否重采（实测这类渲染故障原样重采就会消失）
            iq = meta["stats"]["image_quality"]
            log("!" * 72)
            log(f"!! 警告：{len(iq['corrupted_frames'])} 帧 RGB 疑似渲染损坏，帧号区间 {iq['corrupted_ranges']}")
            log(f"!! 最大品红像素比例 {100 * iq['max_corruption_share']:.2f}%，最大相邻帧差 {iq['max_frame_jump']:.1f}")
            log("!! 状态、深度、实例分割不受影响；建议用 scripts/03_check_images.py 复查，必要时重采")
            log("!" * 72)
        if session is not None:
            # 天气守卫：我们让 SR 根本不生成改天气的节点（scenario._config_weather_open_scenario_class），
            # 这里再核对一次结束时的天气与开头写进 meta 的一致。不一致说明数据的外观与 meta 不符，必须报错
            # （meta 已经写好，出错时数据仍可查看）。
            weather_end = weather_to_dict(world.get_weather())
            if weather_end != meta["weather"]:
                changed = {k: (meta["weather"][k], v) for k, v in weather_end.items() if meta["weather"].get(k) != v}
                raise RuntimeError(f"采集过程中天气被改变了：{changed}")
        return meta
    finally:
        # 清理顺序有讲究（步骤 2 里踩过的坑）：
        #   停传感器和行人控制器 → 把车辆从 Traffic Manager 注销 → 批量销毁 → tick 一步让销毁生效
        #   → 最后才退出同步模式。否则 Traffic Manager 的后台线程会去操作已销毁的车，程序在退出时崩溃。
        # 场景模式：传感器同样先停、先销毁；场景的 actor（含自车）交给 session.close()，
        #   它负责终止行为树、让 SR 销毁它登记的 actor，再清掉 SR 漏登记的（static.trigger.friction）。
        if preview is not None:
            preview.release()
        sensors = rig.sensors if rig is not None else []
        for sensor in sensors:
            sensor.stop()
        if session is None:
            all_vehicles = vehicles + ([ego] if ego is not None else [])
            for controller in controllers:
                controller.stop()
            for vehicle in all_vehicles:
                vehicle.set_autopilot(False, tm_port)
            world.tick()
            client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in sensors + controllers + walkers + all_vehicles])
            world.tick()
        else:
            world.tick()
            client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in sensors])
            world.tick()
            session.close()
        if hidden:
            world.enable_environment_objects(hidden, True)
        traffic_manager.set_synchronous_mode(False)
        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)                     # 把服务器交还成普通的异步模式
