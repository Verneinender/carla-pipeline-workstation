# app/main.py
# -*- coding: utf-8 -*-
import os, sys, cv2, json, time, math, argparse, signal, threading
import numpy as np
import carla
from collections import deque

# ========== 路径 ==========
_CUR = os.path.dirname(__file__)
_PARENT = os.path.dirname(_CUR)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

# ========== 本工程模块 ==========
from config import Cfg
from autoplayer import AutoPlayer
from sensors import SensorHub
from world_io import (
    ensure_map, spawn_ego_and_sensors, spawn_npcs, clear_world_vehicles,
    record_one_step, load_route, init_route_first_frame
)
from record import ensure_dirs, save_calib, save_rgb, save_gt2d_coco
from syncbus import choose_mon_frame
from mod2d.detect2d import detect_boxes, nms_classwise
from mod2d.track2d import TinyTrackerCV
from mod2d.viz2d import draw_rgb, draw_inst
from mod3d.lidar3d import build_3d_boxes

# ========== ROS2（可选） ==========
_ROS_OK = False
try:
    from ros2_pub import ros2_start, ros2_stop
    _ROS_OK = True
except Exception:
    try:
        from .ros2_pub import ros2_start, ros2_stop
        _ROS_OK = True
    except Exception:
        _ROS_OK = False

# ========== RTSP（可选：依赖 GStreamer 的 Python 绑定 gi） ==========
# 采集数据并不需要推流。没装 gi 时不应该让整个程序起不来，所以这里和 ROS2 一样做成可选。
_RTSP_OK = False
try:
    from rtsp_gst import RtspGstServer
    _RTSP_OK = True
except Exception as _e:
    print(f"[RTSP] 不可用，已跳过推流（{type(_e).__name__}: {_e}）")

# === RTSP push guard ===
class _RtspGuard:
    def __init__(self, max_fail=10, cooldown_s=5.0):
        self.fail = 0
        self.max_fail = max_fail
        self.cooldown_s = cooldown_s
        self.next_try_time = 0.0
    def ok(self): return time.time() >= self.next_try_time
    def on_ok(self): self.fail = 0
    def on_fail(self):
        self.fail += 1
        if self.fail >= self.max_fail:
            self.next_try_time = time.time() + self.cooldown_s
            self.fail = 0

# ========== 工具 ==========
def safe_destroy(actors):
    if not actors: return
    for a in actors:
        try:
            if a is None: continue
            try: a.set_autopilot(False)
            except: pass
            try: a.set_simulate_physics(True)
            except: pass
            a.destroy()
        except: pass

def carla_to_ros_points(xyz: np.ndarray) -> np.ndarray:
    if xyz is None or xyz.size == 0: return xyz
    xyz = np.asarray(xyz, dtype=np.float32).copy()
    # CARLA(x,y,z) → ROS(x,-y,z)
    xyz[:, 1] *= -1.0
    return xyz

def carla_to_ros_pose(loc: carla.Location, rot: carla.Rotation):
    x, y, z = float(loc.x), float(loc.y), float(loc.z)
    yaw_rad = math.radians(float(rot.yaw))
    # 与旧版稳定做法一致：y 取反，yaw 取反
    return (x, -y, z), float(-yaw_rad)

def carla_box_to_ros(b: dict) -> dict:
    """CARLA 系 3D 框 -> ROS 系：y→-y，yaw→-yaw，并归一化到[-pi,pi]。同时透传 tag/class_id/num_points。"""
    if not b: return b
    cx, cy, cz = b["center"]; sz = b["size"]; yaw = float(b["yaw"])
    # 归一化 yaw
    while yaw > math.pi:  yaw -= 2*math.pi
    while yaw < -math.pi: yaw += 2*math.pi
    yaw = -yaw  # 与 y 取反保持一致
    out = dict(
        center=[float(cx), float(-cy), float(cz)],
        size=[float(sz[0]), float(sz[1]), float(sz[2])],
        yaw=float(yaw),
        id=b.get("inst_id", b.get("id", -1)),  # 兼容字段名
    )
    # 透传可选字段
    if "tag" in b:        out["tag"] = int(b["tag"])
    if "class_id" in b:   out["class_id"] = int(b["class_id"])
    if "num_points" in b: out["num_points"] = int(b["num_points"])
    return out

# ====== 类别过滤配置（按你的 category_id）======
BICYCLE_IDS = {3}
MOTOR_IDS   = {4}

# ========== 参数 ==========
def build_cfg_from_args(args) -> Cfg:
    # tracker: 默认 disable
    use_tracker = (args.tracker == "enable")

    # 3D：默认 enable
    enable_3d = (args.three_d == "enable")

    cfg = Cfg(
        mode=args.mode, host=args.host, port=args.port, tm_port=args.tm_port,
        map_name=args.map, num_vehicles=args.num_vehicles,
        fps=20,  # 固定 20
        width=args.width, height=args.height, fov=args.fov,
        out_root=args.out, save_during_playback=args.save_during_playback,
        use_tracker=use_tracker,
        ema_alpha=args.ema_alpha, miss_tolerance=args.tracker_miss_tolerance,
        match_iou=args.tracker_match_iou, vel_alpha=args.vel_alpha,
        max_det_dist_m=args.max_dist_m,
        depth_far_m=args.depth_far, depth_mask_samples=args.depth_mask_samples,
        depth_min_samples=args.depth_min_samples, depth_near_only_pix=args.depth_near_only_pix,
        depth_scale_up=args.depth_scale_up,
        rtsp_enable=(_RTSP_OK and args.rtsp == "enable"),
        rtsp_address=args.rtsp_address, rtsp_port=args.rtsp_port,
        path_rgb_raw="/rgb", path_rgb_vis="/rgb_vis", path_inst_vis="/inst_vis",
        rtsp_encoder=args.rtsp_encoder, rtsp_bitrate_kbps=args.rtsp_bitrate_kbps,
        autoplay=True, player="ffplay"
    )
    # 固定传感器设置（相机/雷达 20Hz）
    cfg.sensor_tick  = 0.05
    # 2D 小目标单边阈值
    cfg.min_box_side_px = max(1, int(args.min_box_side))
    # 3D 开关
    cfg.enable_3d = enable_3d
    # route-file
    cfg.route_file = args.route_file or ""
    return cfg

def main():
    ap = argparse.ArgumentParser()
    # 基本
    ap.add_argument("--mode", type=str, default="STREAM", choices=["RECORD","PLAYBACK","STREAM"])
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--map", type=str, default="Town10HD_Opt")
    ap.add_argument("--num-vehicles", type=int, default=40)
    # 分辨率/视场
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fov", type=float, default=90.0)
    # IO
    ap.add_argument("--out", type=str, default="./dataset_root")
    ap.add_argument("--save-during-playback", action="store_true")
    # 路线（统一入口）
    ap.add_argument("--route-file", type=str, default="", help="指定 route.json；STREAM/PLAYBACK 均可使用；为空时 STREAM 随机、PLAYBACK 读 <out>/meta/route.json")
    # 2D：tracker 合并
    ap.add_argument("--tracker", type=str, default="disable", choices=["enable","disable"])
    ap.add_argument("--tracker-match-iou", type=float, default=0.6)
    ap.add_argument("--tracker-miss-tolerance", type=int, default=1)
    ap.add_argument("--ema-alpha", type=float, default=0.35)  # 如不开跟踪也不影响
    ap.add_argument("--vel-alpha", type=float, default=0.5)
    ap.add_argument("--max-dist-m", type=float, default=70.0)
    ap.add_argument("--min-box-side", type=int, default=5)
    # 深度采样（保留）
    ap.add_argument("--depth-far", type=float, default=500.0)
    ap.add_argument("--depth-mask-samples", type=int, default=64)
    ap.add_argument("--depth-min-samples", type=int, default=12)
    ap.add_argument("--depth-near-only-pix", type=float, default=50.0)
    ap.add_argument("--depth-scale-up", type=float, default=1.15)
    # 运行控制
    ap.add_argument("--max-frames", type=int, default=0, help="走完这么多帧后自动停止；0 表示一直跑到 Ctrl+C")
    ap.add_argument("--preview-video", type=str, default="", help="把带框的预览画面写成 mp4（不依赖 RTSP）")
    # RTSP（默认开，固定 gst；没装 gi 时自动跳过）
    ap.add_argument("--rtsp", type=str, default="enable", choices=["enable","disable"])
    ap.add_argument("--rtsp-address", type=str, default="0.0.0.0")
    ap.add_argument("--rtsp-port", type=int, default=8554)
    ap.add_argument("--rtsp-encoder", type=str, default="x264enc", choices=["x264enc"])
    ap.add_argument("--rtsp-bitrate-kbps", type=int, default=4000)
    # 3D（启停）
    ap.add_argument("--3d", dest="three_d", type=str, default="enable", choices=["enable","disable"], help="启用/关闭 3D（点云+3D框+ROS2发布）")

    args = ap.parse_args()
    cfg = build_cfg_from_args(args)

    # ===== CARLA =====
    client = carla.Client(cfg.host, cfg.port); client.set_timeout(15.0)
    world = client.get_world()
    settings_bak = world.get_settings()

    # 固定物理 20Hz
    st = world.get_settings()
    st.synchronous_mode = True
    st.fixed_delta_seconds = 0.05
    world.apply_settings(st)

    # STREAM 随机场景时根据 map 切换
    if (cfg.mode in ("RECORD","STREAM")) and (not cfg.route_file) and cfg.map_name:
        world = ensure_map(client, world, cfg.map_name)

    bp = world.get_blueprint_library()

    tm = None
    # 随机场景（非路线）
    if (cfg.mode in ("RECORD","STREAM")) and (not cfg.route_file):
        tm = client.get_trafficmanager(cfg.tm_port)
        tm.set_synchronous_mode(True)
        tm.set_global_distance_to_leading_vehicle(2.5)
        tm.global_percentage_speed_difference(0.0)
        print("[TM] on")

    lock = threading.Lock()

    ego = spawn_ego_and_sensors(world, bp, cfg)
    autopilot = (cfg.mode in ("RECORD","STREAM")) and (not cfg.route_file)
    ego.set_autopilot(autopilot, cfg.tm_port)

    hub = SensorHub(world, bp, ego, cfg, lock)
    # 相机固定 20Hz
    hub.spawn_rgb_inst_depth()
    # LiDAR 仅在启用 3D 时创建
    if cfg.enable_3d:
        hub.spawn_semantic_lidar()
    print("[Spawn] Ego & sensors ready.")

    npcs = []
    if (cfg.mode in ("RECORD","STREAM")) and (not cfg.route_file):
        npcs = spawn_npcs(world, bp, cfg.tm_port, cfg.num_vehicles)

    # ===== RTSP（常开，gst）=====
    rtsp = None
    rtsp_guard = None
    if cfg.rtsp_enable:
        try:
            # 兼容新旧 rtsp_gst 实现
            try:
                rtsp = RtspGstServer(width=cfg.width, height=cfg.height, fps=cfg.fps, base_port=cfg.rtsp_port,
                                     encoder=cfg.rtsp_encoder, bitrate_kbps=cfg.rtsp_bitrate_kbps)
            except TypeError:
                rtsp = RtspGstServer(width=cfg.width, height=cfg.height, fps=cfg.fps, base_port=cfg.rtsp_port)
            print(f"[RTSP] server kind=gst at rtsp://{cfg.rtsp_address}:{cfg.rtsp_port}")
            rtsp.add_path(cfg.path_rgb_vis)
            rtsp.add_path(cfg.path_inst_vis)
            if cfg.mode == "STREAM":
                rtsp.add_path(cfg.path_rgb_raw)
            rtsp_guard = _RtspGuard(max_fail=10, cooldown_s=5.0)
        except Exception as e:
            print("[RTSP] init failed]:", repr(e))
            rtsp = None
            cfg.rtsp_enable = False

    # AutoPlayer 常驻（ffplay）
    player = AutoPlayer(player="ffplay") if (cfg.rtsp_enable and rtsp is not None) else None
    if player:
        base = f"rtsp://{cfg.rtsp_address}:{cfg.rtsp_port}"
        urls = [f"{base}{cfg.path_rgb_vis}", f"{base}{cfg.path_inst_vis}"]
        titles = ["RGB (vis)","INST (vis)"]
        if cfg.mode=="STREAM":
            urls.append(f"{base}{cfg.path_rgb_raw}")
            titles.append("RGB (raw)")
        try:
            player.start(urls, titles)
        except Exception as e:
            print("[AutoPlay] start failed:", repr(e))

    # ===== ROS2 =====
    ros_node = None
    if _ROS_OK:
        try:
            ros_node = ros2_start()
            print("[ROS2] publishers ready: /carla/points (if 3D), /carla/boxes (if 3D), TF map->base_link")
        except Exception as e:
            print("[ROS2] init failed:", e)
            ros_node = None

    # 路线选择
    def route_json_path_default():
        return os.path.join(cfg.out_root, "meta", "route.json")

    play_steps = None; play_total = 0; play_idx = 0
    # 若指定了 route-file，STREAM/PLAYBACK 都按路线跑；否则 PLAYBACK 读默认；RECORD 忽略
    if cfg.mode in ("PLAYBACK","STREAM"):
        route_path = cfg.route_file or (route_json_path_default() if cfg.mode=="PLAYBACK" else "")
        if route_path:
            try:
                r = load_route(route_path)
                need_map = r.get("map","")
                if need_map:
                    world = ensure_map(client, world, need_map)
                    bp = world.get_blueprint_library()
                play_steps = r.get("steps", [])
                play_total = len(play_steps); play_idx = 0
                print(f"[Route] steps={play_total} from {route_path}")
                # STREAM/PLAYBACK：按路线运行前先清空随机 NPC（如果之前创建了）
                if cfg.mode == "STREAM":
                    clear_world_vehicles(world)
                    npcs = init_route_first_frame(world, bp, ego, play_steps)
            except Exception as e:
                print("[Route] load failed]:", e)

    if cfg.mode=="PLAYBACK" and (play_steps is not None):
        clear_world_vehicles(world)
        npcs = init_route_first_frame(world, bp, ego, play_steps)

    # 相机内参
    hfov = math.radians(cfg.fov)
    vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * (cfg.height / cfg.width))
    fy = cfg.height / (2.0 * math.tan(vfov / 2.0)); fx = fy

    ensure_dirs(cfg.out_root)
    save_calib(cfg.out_root, fx, fy, cfg.width, cfg.height, cfg.fov)

    tracker = TinyTrackerCV(cfg.ema_alpha, cfg.miss_tolerance, cfg.match_iou, cfg.vel_alpha) if cfg.use_tracker else None
    turn_cooldown = 0

    index_lines = []
    frame_idx = 0
    route_rec = dict(map=str(world.get_map().name), steps=[])

    stop_flag = {"val": False}
    def _sigint(sig, frm): stop_flag["val"] = True
    signal.signal(signal.SIGINT, _sigint)

    preview_writer = None
    if args.preview_video:
        os.makedirs(os.path.dirname(os.path.abspath(args.preview_video)), exist_ok=True)
        preview_writer = cv2.VideoWriter(args.preview_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cfg.fps, (cfg.width, cfg.height))
    n_ticks = 0

    try:
        last_yaw_deg=None

        while True:
            world.tick()
            n_ticks += 1
            if stop_flag["val"]:
                print("[Main] user interrupt.")
                break
            if args.max_frames > 0 and n_ticks > args.max_frames:
                print(f"[Main] reached --max-frames={args.max_frames}.")
                break

            fid = world.get_snapshot().frame
            ts_ns = time.time_ns()

            # 转向判定 + 有符号 yaw 像素补偿（仅用于跟踪时）
            try:
                yaw_deg = float(ego.get_transform().rotation.yaw)
            except:
                yaw_deg = 0.0
            dy = 0.0
            if last_yaw_deg is not None:
                dy = yaw_deg - last_yaw_deg
                if dy > 180: dy -= 360
                if dy < -180: dy += 360
            last_yaw_deg = yaw_deg
            dyaw_rad = math.radians(dy)
            yaw_dx_pix = -fx * dyaw_rad

            yaw_rate = abs(dy) / 0.05    # 20Hz
            turning_hard = (yaw_rate > 30.0)      # deg/s
            turn_cooldown = 5 if turning_hard else max(0, turn_cooldown - 1)
            turning_guard = turning_hard or (turn_cooldown > 0)

            # 回放/按路线推进
            if (cfg.mode=="PLAYBACK") or (cfg.mode=="STREAM" and play_steps is not None):
                if play_steps and play_idx < play_total:
                    step = play_steps[play_idx]
                    et = step["ego"]["transform"]
                    ego.set_transform(carla.Transform(
                        carla.Location(*et["location"]),
                        carla.Rotation(roll=et["rotation"][0], pitch=et["rotation"][1], yaw=et["rotation"][2])
                    ))
                    # 如果预先初始化了 npcs，就同步它们
                    for i, n in enumerate(step.get("npcs", [])):
                        if i >= len(npcs): break
                        tr = n["transform"]
                        npcs[i].set_transform(carla.Transform(
                            carla.Location(*tr["location"]),
                            carla.Rotation(roll=tr["rotation"][0], pitch=tr["rotation"][1], yaw=tr["rotation"][2])
                        ))
                    play_idx += 1
                else:
                    if cfg.mode=="PLAYBACK":
                        print("[PLAYBACK] finished. auto-stop.")
                        break
                    else:
                        # STREAM 下按路线跑一遍就停在最后一帧
                        pass

            # 同步取帧
            with hub.lock:
                fmon = choose_mon_frame([hub.cache["rgb"], hub.cache["inst"], hub.cache["depth"]], None, fid)
                rgb_m   = hub.cache["rgb"].get(fmon)   if fmon is not None else None
                inst_m  = hub.cache["inst"].get(fmon)  if fmon is not None else None
                depth_m = hub.cache["depth"].get(fmon) if fmon is not None else None
                lidar_frame = max(hub.cache["lidar"].keys()) if (cfg.enable_3d and hub.cache["lidar"]) else None
                lidar_pack  = hub.cache["lidar"].get(lidar_frame) if lidar_frame is not None else None

            # 2D：检测→单边过滤→NMS→（跟踪或直出）
            if inst_m is not None:
                boxes_raw = detect_boxes(inst_m, depth_m, cfg, fx, fy)

                # 单边过滤：任一边 < min_box_side_px 直接过滤
                tmp = []
                for b in boxes_raw:
                    x,y,w,h = b["bbox"]
                    if (w < cfg.min_box_side_px) or (h < cfg.min_box_side_px):
                        continue
                    tmp.append(b)
                boxes_raw = tmp

                # 类 + 距离过滤（自行车/摩托更严格；只影响显示）
                filtered = []
                for b in boxes_raw:
                    cls = int(b.get("category_id", -1))
                    x, y, w, h = b["bbox"]
                    depth = float(b.get("depth_est", 1e9))
                    if cls in (BICYCLE_IDS | MOTOR_IDS):
                        min_h = max(22.0, 1800.0 / max(10.0, depth))
                        if h < min_h: continue
                        if float(b.get("score",1.0)) < 0.6: continue
                    filtered.append(b)
                boxes_raw = filtered

                nms_thr = 0.65 if turning_guard else 0.75
                boxes_raw = nms_classwise(boxes_raw, nms_thr)

                if tracker is not None and cfg.use_tracker and rgb_m is not None:
                    H0, W0 = inst_m.shape[0], inst_m.shape[1]
                    tracker.match_iou = (0.50 if turning_guard else tracker.match_iou_default)
                    tracker.allow_create = (not turning_guard) or any(b["category_id"] in (1,2) for b in boxes_raw)
                    boxes_draw = tracker.update(boxes_raw, W0, H0, yaw_dx_pix=yaw_dx_pix)
                else:
                    boxes_draw = boxes_raw  # 每帧直出

                boxes_draw = [b for b in boxes_draw if float(b.get("depth_est", 0.0)) <= cfg.max_det_dist_m]

                if turning_guard and cfg.use_tracker:
                    boxes_draw = [b for b in boxes_draw if int(b.get("last_seen",0)) <= 1]
            else:
                try:
                    boxes_draw = boxes_draw
                except NameError:
                    boxes_draw = []

            # === 3D（仅在启用 3D 时执行）：语义激光 → ROI → 3D 框 ===
            boxes3d_ros = []
            xyz_ros_roi = None
            sem_roi = None  # 确保定义
            if cfg.enable_3d and (lidar_pack is not None):
                xyz_carla, sem_u32, inst_i32 = lidar_pack  # CARLA 坐标
                # 先在 CARLA 系做 ROI：x∈[-10, max], y∈[-20,20]
                if xyz_carla.size:
                    cx = xyz_carla[:, 0]; cy = xyz_carla[:, 1]
                    keep_roi = (cx >= -10.0) & (cx <= float(cfg.max_det_dist_m)) & (cy >= -20.0) & (cy <= 20.0)
                    if keep_roi.any():
                        xyz_carla_roi = xyz_carla[keep_roi]
                        sem_roi       = sem_u32[keep_roi] if sem_u32 is not None else None
                        inst_roi      = inst_i32[keep_roi] if inst_i32 is not None else None
                    else:
                        xyz_carla_roi = xyz_carla[:0]
                        sem_roi       = sem_u32[:0] if sem_u32 is not None else None
                        inst_roi      = inst_i32[:0] if inst_i32 is not None else None
                else:
                    xyz_carla_roi = xyz_carla
                    sem_roi       = sem_u32
                    inst_roi      = inst_i32

                # 转 ROS 用于发布/可视化（保持与 ROI 一致）
                xyz_ros_roi = carla_to_ros_points(xyz_carla_roi)

                # 3D 框：在 ROI 点上构建（含 inst<=0 “非 NPC 车辆” 聚类）
                boxes3d_carla = build_3d_boxes(
                    xyz_carla_roi, sem_roi, inst_roi,
                    cfg.max_det_dist_m, min_points=12
                )

                # --- 方向规整：长边朝向 + 90°条件旋转 ---
                for b in boxes3d_carla:
                    sz = list(b.get("size",[0,0,0]))
                    if len(sz) == 3 and sz[0] < sz[1]:
                        # 交换长宽，并旋转 +90°
                        sz[0], sz[1] = sz[1], sz[0]
                        b["size"] = sz
                        b["yaw"] = float(b.get("yaw", 0.0) + math.pi/2.0)
                    # yaw 归一
                    y = float(b.get("yaw", 0.0))
                    while y > math.pi:  y -= 2*math.pi
                    while y < -math.pi: y += 2*math.pi
                    b["yaw"] = y

                # 二次 ROI（按中心点），确保框也在 ROI 内
                boxes3d_carla_roi = []
                for b in boxes3d_carla:
                    cx2, cy2, cz2 = b["center"]
                    if (-10.0 <= cx2 <= float(cfg.max_det_dist_m)) and (-20.0 <= cy2 <= 20.0):
                        boxes3d_carla_roi.append(b)

                # 转 ROS 框
                boxes3d_ros = [carla_box_to_ros(b) for b in boxes3d_carla_roi]

            # 发布 ROS2（TF 始终；点云/框仅在启用 3D 时）
            if 'ros_node' in locals() and (ros_node is not None):
                try:
                    ego_tr = ego.get_transform()
                    (tx, ty, tz), yaw_ros = carla_to_ros_pose(ego_tr.location, ego_tr.rotation)
                    ros_node.pub_tf_base_link([tx, ty, tz], yaw_ros, parent_frame="map", child_frame="base_link", max_hz=30.0)
                    if cfg.enable_3d and (xyz_ros_roi is not None):
                        ros_node.pub_pointcloud_sem(xyz_ros_roi, sem_roi, frame_id="base_link")
                    if cfg.enable_3d and boxes3d_ros:
                        ros_node.pub_boxes(boxes3d_ros, frame_id="base_link")
                except Exception as e:
                    print("[ROS2] publish error:", e)

            # ======= 仅在 PLAYBACK + 保存时导出（含 2D 实例 ID；3D/点云仅在启用 3D 时保存）=======
            def _inject_ids_for_save(bxs):
                out = []
                for b in bxs:
                    nb = dict(b)
                    iid = nb.get("instance_id", nb.get("id", -1))
                    nb["id"] = int(iid) if iid is not None else -1
                    out.append(nb)
                return out

            if cfg.mode=="PLAYBACK" and cfg.save_during_playback and (rgb_m is not None):
                seq_dir = os.path.join(cfg.out_root,"frames", f"{frame_idx:06d}")
                os.makedirs(seq_dir, exist_ok=True)

                # 保存 RGB
                save_rgb(os.path.join(seq_dir,"rgb.png"), rgb_m)

                # 保存 2D（写入实例 ID）
                boxes_to_save = _inject_ids_for_save(boxes_draw)
                save_gt2d_coco(os.path.join(seq_dir,"gt_2d_coco.json"), boxes_to_save, cfg.width, cfg.height)

                # 保存 3D（仅启用 3D 时；点云 + 框，剔除 ego 框）
                if cfg.enable_3d and (xyz_ros_roi is not None):
                    np.savez_compressed(os.path.join(seq_dir,"lidar_sem.npz"), xyz=xyz_ros_roi)
                    # 剔除 ego：近原点(0,0)的框认为是自车（阈值可按需调整）
                    boxes3d_save = []
                    for b in boxes3d_ros:
                        cx3, cy3, cz3 = b["center"]
                        if (abs(cx3) < 2.0) and (abs(cy3) < 1.0):
                            continue
                        boxes3d_save.append(b)
                    with open(os.path.join(seq_dir,"gt_3d.json"),"w",encoding="utf-8") as f:
                        json.dump(dict(boxes=boxes3d_save), f, ensure_ascii=False, indent=2)

                # 时间索引
                with open(os.path.join(seq_dir,"timestamp.txt"),"w") as f:
                    f.write(str(ts_ns))
                index_lines.append(f"{frame_idx:06d},{fid},{ts_ns}\n")
                frame_idx += 1

            # 录制（RECORD）——不保存 2D/3D，仅记录路线
            if cfg.mode=="RECORD":
                index_lines.append(f"{frame_idx:06d},{fid},{time.time_ns()}\n")
                route_rec["steps"].append(record_one_step(world, ego))
                frame_idx += 1

            # RTSP 推流（20Hz）
            if rgb_m is not None:
                rgb_raw = rgb_m[:, :, :3]
            else:
                rgb_raw = np.zeros((cfg.height, cfg.width, 3), np.uint8)

            # 自行车/摩托轻度瘦身（仅显示）
            vis_boxes = []
            for b in boxes_draw:
                b = dict(b)
                cls = int(b.get("category_id",-1))
                if cls in (BICYCLE_IDS | MOTOR_IDS):
                    x,y,w,h = b["bbox"]; k = 0.9
                    b["bbox"] = [x + w*(1-k)/2.0, y + h*(1-k)/2.0, w*k, h*k]
                vis_boxes.append(b)

            rgb_vis = draw_rgb(rgb_raw, vis_boxes, f"{cfg.mode} fid={fid} effFPS=20 Dmax={cfg.max_det_dist_m:.0f}m ")
            if inst_m is not None:
                inst_vis = draw_inst(inst_m, vis_boxes)
            else:
                inst_vis = np.zeros_like(rgb_raw); cv2.putText(inst_vis,"waiting inst...",(16,36),
                                                               cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            if preview_writer is not None and rgb_m is not None:
                preview_writer.write(np.ascontiguousarray(rgb_vis))

            if cfg.rtsp_enable and rtsp is not None:
                if rtsp_guard.ok():
                    try:
                        rtsp.push(cfg.path_rgb_vis,  rgb_vis)
                        rtsp.push(cfg.path_inst_vis, inst_vis)
                        if cfg.mode=="STREAM":
                            rtsp.push(cfg.path_rgb_raw, rgb_raw)
                        rtsp_guard.on_ok()
                    except Exception as e:
                        print("[RTSP] push failed:", repr(e))
                        rtsp_guard.on_fail()

    finally:
        try:
            if preview_writer is not None:
                preview_writer.release()
                print(f"[Save] preview video -> {args.preview_video}")
        except Exception as e:
            print("[Save] preview video failed:", e)
        try:
            if 'index_lines' in locals() and index_lines:
                with open(os.path.join(cfg.out_root,"index.csv"),"w",encoding="utf-8") as f:
                    f.writelines(index_lines)
                print(f"[Save] index.csv -> {os.path.join(cfg.out_root,'index.csv')}")
            if cfg.mode=="RECORD":
                os.makedirs(os.path.join(cfg.out_root,"meta"), exist_ok=True)
                with open(os.path.join(cfg.out_root,"meta","route.json"),"w",encoding="utf-8") as f:
                    json.dump(route_rec, f, ensure_ascii=False, indent=2)
                print(f"[Save] route.json -> {os.path.join(cfg.out_root,'meta','route.json')}")
        except Exception as e:
            print("[Save] failed:", e)

        try:
            if 'ros_node' in locals() and ros_node is not None:
                ros2_stop(ros_node)
        except: pass

        try:
            for s in getattr(hub,"sensors",{}).values():
                try: s.stop()
                except: pass
        except: pass

        try: safe_destroy(list(getattr(hub,"sensors",{}).values()))
        except: pass
        try: safe_destroy(npcs)
        except: pass
        try: safe_destroy([ego])
        except: pass

        try:
            if tm is not None: tm.set_synchronous_mode(False)
        except: pass
        try:
            world.apply_settings(settings_bak)
        except: pass

        try:
            if rtsp is not None: rtsp.close()
        except: pass

if __name__ == "__main__":
    main()

