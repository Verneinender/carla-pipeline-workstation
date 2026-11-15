# app/config.py
# -*- coding: utf-8 -*-
from dataclasses import dataclass

@dataclass
class Cfg:
    # 模式与通信
    mode: str = "RECORD"               # RECORD / PLAYBACK / STREAM
    host: str = "127.0.0.1"
    port: int = 2000
    tm_port: int = 8000

    # 地图与NPC
    map_name: str = "Town10HD_Opt"
    num_vehicles: int = 40
    fps: int = 20                 # 固定 20Hz
    sensor_tick: float = 0.05     # 与 fps 对应

    # 相机参数
    width: int = 960
    height: int = 540
    fov: float = 90.0

    # 2D 检测
    max_det_dist_m: float = 70.0
    min_box_side_px: int = 5

    # 用于像素高度→距离的参考车高（米）
    # detect2d.py 中的 est_dist_from_box 会用到该值
    ref_car_h_m: float = 1.6

    # 2D 跟踪器
    use_tracker: bool = False
    match_iou: float = 0.25
    miss_tolerance: int = 1
    ema_alpha: float = 0.6
    vel_alpha: float = 0.7

    # 深度估计
    depth_far_m: float = 500.0
    depth_mask_samples: int = 64
    depth_min_samples: int = 12
    depth_near_only_pix: float = 50.0
    depth_scale_up: float = 1.15

    # 输出设置
    out_root: str = "../dataset_root"
    save_during_playback: bool = False
    route_file: str = ""

    # RTSP 设置（常开）
    rtsp_enable: bool = True
    rtsp_address: str = "0.0.0.0"
    rtsp_port: int = 8554
    rtsp_encoder: str = "x264enc"
    rtsp_bitrate_kbps: int = 4000
    autoplay: bool = True
    player: str = "ffplay"
    path_rgb_raw: str = "/rgb"
    path_rgb_vis: str = "/rgb_vis"
    path_inst_vis: str = "/inst_vis"

    # LiDAR 设置（3D）
    enable_3d: bool = True
    lidar_points_per_second: int = 800000
    lidar_channels: int = 48
    lidar_range: float = 120.0
    lidar_rotation_frequency: float = 20.0
    lidar_upper_fov: float = 10.0
    lidar_lower_fov: float = -30.0
    lidar_noise_std: float = 0.0
    save_pointcloud_npz: bool = True

