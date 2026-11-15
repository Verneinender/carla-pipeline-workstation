# CARLA 2D/3D 真值采集与可视化（2025 更新版）

本项目基于 **CARLA 0.9.15**，用于：
- 生成并保存 **2D/3D 真值数据**；
- 通过 **ROS2** 实时发布点云与 3D 框；
- 通过 **RTSP(GStreamer)** 推流到 ffplay；
- 在 **RViz2** 中同步可视化点云与 3D 框。

---

## 📁 项目结构

```
project/
├─ app/
│  ├─ main.py                # 主程序（RECORD / PLAYBACK / STREAM）
│  ├─ sensors.py             # 传感器装配：RGB / INST / DEPTH / LiDAR
│  ├─ ros2_pub.py            # ROS2 发布：PointCloud2 / MarkerArray / TF
│  ├─ record.py              # 数据落盘：2D COCO + 3D JSON
│  ├─ world_io.py            # 地图、NPC、回放路径
│  ├─ syncbus.py             # 多传感器同步
│  ├─ autoplayer.py          # 自动播放 ffplay
│  ├─ config.py              # 全局配置对象
│  ├─ rtsp_gst.py            # RTSP 服务（GStreamer 实现）
│  ├─ mod2d/
│  │  ├─ detect2d.py         # 2D 框生成 + 深度估计
│  │  ├─ track2d.py          # 2D 轻量跟踪
│  │  └─ viz2d.py            # 2D 绘制
│  ├─ mod3d/
│  │  ├─ lidar3d.py          # 3D 聚类 + 有向包围盒
│  │  └─ viz3d.py            # 可选的 BEV 可视化（已弃用）
│  └─ ...
├─ tools/
│  └─ rviz/
│     └─ carla_points_boxes.rviz  # RViz2 配置文件
├─ run.sh                    # 启动脚本（ROS2 + RViz + STREAM）
└─ README.md
```

---

## 🚀 快速启动

1. **准备环境**
   - 安装 **CARLA 0.9.15**（建议 `CarlaUE4.sh -quality-level=Epic -opengl`）
   - 安装 **ROS 2 (Humble / Iron / Jazzy)** 并安装 `rviz2`
   - 安装 ffmpeg（确保 `ffplay` 可用）

2. **启动 CARLA**
   ```bash
   ./CarlaUE4.sh -quality-level=Epic -opengl
   ```

3. **一键启动仿真与可视化**
   ```bash
   chmod +x run.sh
   ./run.sh
   ```

该脚本会自动：
- 加载 ROS2 环境并设置 RMW；
- 启动 `main.py`（STREAM 模式）；
- 打开 RTSP（gst, x264enc, 4000kbps）并自动 ffplay 播放；
- 启动 RViz2 显示点云与 3D 框。

---

## 🧭 模式说明

| 模式 | 功能 | 是否保存数据 |
|------|------|--------------|
| RECORD | 实时仿真并记录自车与NPC轨迹 | ❌ |
| PLAYBACK | 回放 RECORD 记录或指定路线 | ✅（配合 `--save-during-playback`） |
| STREAM | 实时仿真 + ROS2 发布 + RTSP 推流 | ❌ |

> 固定物理步长与传感器 Tick：**20 Hz (0.05s)**，保证时间同步。

---

## 🧩 ROS 2 发布主题

| 话题 | 类型 | 坐标系 | 描述 |
|------|------|--------|------|
| `/carla/points` | `sensor_msgs/PointCloud2` | `base_link` | 点云（按语义上色） |
| `/carla/boxes` | `visualization_msgs/MarkerArray` | `base_link` | 3D 检测框 |
| TF | `map → base_link` | | 自车位姿变换 |

---

## 💾 数据保存（PLAYBACK + `--save-during-playback`）

保存路径：`<out_root>/frames/<frame_id>/`

文件说明：
- `rgb.png`：RGB 图像（W×H）
- `gt_2d_coco.json`：COCO 格式（含 `bbox`, `category_id`, `inst_id`, `depth_est`）
- `lidar_sem.npz`：点云（ROS base_link 坐标）
- `gt_3d.json`：3D 框（含 `center`, `size`, `yaw`, `id`, `tag`, `class_id`, `num_points`）  
  - **剔除 Ego 框**（原点附近）

---

## ⚙️ 参数说明（常用参数优先）

### 🎬 基本运行参数
| 参数 | 默认 | 说明 |
|------|------|------|
| `--mode {STREAM, RECORD, PLAYBACK}` | STREAM | 运行模式 |
| `--map <str>` | Town10HD_Opt | 加载的 CARLA 地图 |
| `--num-vehicles <int>` | 40 | 场景中 NPC 数量 |
| `--width` / `--height` | 960×540 | 摄像头分辨率 |
| `--fov` | 90 | 摄像头视场角 (°) |
| `--out <path>` | ./dataset_root | 输出根目录 |
| `--save-during-playback` | 否 | PLAYBACK 模式下是否保存逐帧数据 |
| `--route-file <path>` | 空 | 指定路线文件。若为空：STREAM 随机、PLAYBACK 读 `<out>/meta/route.json` |

---

### 🧠 2D 检测与跟踪参数
| 参数 | 默认 | 说明 |
|------|------|------|
| `--tracker {enable, disable}` | disable | 是否开启 2D 目标跟踪 |
| `--tracker-match-iou` | 0.6 | 匹配阈值。值越高越严格，越低越容易关联错误 |
| `--tracker-miss-tolerance` | 1 | 容忍丢失帧数。越小越易丢框，越大越可能托影 |
| `--min-box-side` | 5 | 小目标过滤阈值（任意边小于该值即丢弃） |
| `--max-dist-m` | 70 | 最大检测距离（超过不绘制/保存） |

> 推荐组合：  
> - 实时无跟踪（默认）：`--tracker disable`  
> - 跟踪平滑版：`--tracker enable --tracker-match-iou 0.5 --tracker-miss-tolerance 2`

---

### 🛰️ 3D 点云与框
| 参数 | 默认 | 说明 |
|------|------|------|
| `--3d {enable, disable}` | enable | 控制是否启用 3D 相关功能 |
|  |  | - enable：创建语义 LiDAR、构建并发布 3D 框和点云 |
|  |  | - disable：关闭 LiDAR、停止 3D 发布与保存 |
| 自动 ROS2 发布 | — | 随 3D 启用自动开启（/carla/points, /carla/boxes） |
| RTSP 推流 | gst + x264enc | 固定开启（用于窗口监控） |

---

### 🖥️ RTSP 参数
| 参数 | 默认 | 说明 |
|------|------|------|
| `--rtsp-address` | 0.0.0.0 | RTSP 服务监听地址 |
| `--rtsp-port` | 8554 | RTSP 端口 |
| `--rtsp-encoder` | x264enc | GStreamer 编码器 |
| `--rtsp-bitrate-kbps` | 4000 | 推流码率 (kbps) |
| 播放器 | ffplay | 自动弹出窗口播放推流 |
| 后端 | gst | 固定后端，不可更改 |
| 路径 | `/rgb_vis` `/inst_vis` `/rgb` | 分别对应显示、实例分割、原始画面 |

---

### 🌊 深度采样参数（2D 深度估计）
| 参数 | 默认 | 功能 |
|------|------|------|
| `--depth-far` | 1000.0 | 超出此距离的像素视为无效（过滤深度穿帮） |
| `--depth-mask-samples` | 64 | 每个目标采样的深度像素数（越多越稳，越慢） |
| `--depth-min-samples` | 12 | 最小有效样本数（少于此值视为无效估计） |
| `--depth-near-only-pix` | 50.0 | 仅取框中心附近区域（防止背景干扰） |
| `--depth-scale-up` | 1.15 | 全局深度补偿系数（用于系统性误差校正） |

---

### 🧰 不常用调试参数（内部或高阶使用）
| 参数 | 默认 | 说明 |
|------|------|------|
| `--ema-alpha` | 0.35 | 跟踪指数平滑权重（越大越平滑，越滞后） |
| `--vel-alpha` | 0.5 | 跟踪速度平滑权重 |
| `--host` / `--port` | 127.0.0.1 / 2000 | CARLA 服务器地址与端口 |
| `--tm-port` | 8000 | TrafficManager 端口 |
| 固定 Tick | 0.05 s | 物理与传感器同步速率（20Hz） |

---

## 🧠 运行示例

### 1️⃣ 实时监控（3D + ROS2 + RTSP）
```bash
./run.sh
```

### 2️⃣ 按指定路线播放
```bash
./run.sh --route-file=/path/to/route.json
```

### 3️⃣ 纯 2D 模式（禁用 3D）
```bash
./run.sh --3d=disable
```

### 4️⃣ 启用 2D 跟踪
```bash
./run.sh --tracker=enable
```

---

## 💡 调参技巧

- **深度估计抖动大** → 提高 `--depth-mask-samples` 或降低 `--depth-near-only-pix`  
- **2D 框托影明显** → 降低 `--tracker-miss-tolerance`，或直接关闭跟踪  
- **远处点云缺失** → 提高 `--max-dist-m`（建议 ≤80）  
- **3D 框连成一块** → 调小 `lidar3d.py` 中 `_AXIS_GAP_THR`（默认 1.1m）  
- **RTSP 延迟** → 减小 `--rtsp-bitrate-kbps` 或检查网络负载  

---

## 🧱 数据处理流程简图

**2D：**
```
Instance Image → Connected Components → BBox
             ↓
        Depth Sampling
             ↓
     Box Filtering + NMS
             ↓
     (Tracking, optional)
             ↓
      COCO + Visualization
```

**3D：**
```
Semantic LiDAR (x,y,z,sem,inst)
        ↓
        ROI Filter (-10<x<max, -20<y<20)
        ↓
    Instance Merge / Spatial Cluster
        ↓
   PCA Orientation + OBB Fitting
        ↓
   Convert to ROS Base_Link + Publish
```

---

## 🧭 常见问题

**Q1. 为什么没有 RTSP 窗口？**  
A: 检查日志是否有 `[RTSP-GST] path ready...`。若报 “unexpected keyword encoder”，请更新 `rtsp_gst.py`（或使用 main.py 的兼容回退逻辑）。

**Q2. ROS2 没有点云显示？**  
A: 确认 `--3d enable`，且 RViz Fixed Frame 设置为 `base_link`。

**Q3. 运行速度慢？**  
A: 保持 20Hz 固定步长是为同步，CPU 占用高是正常的。降低分辨率可减负载。

**Q4. 非 NPC 车辆没框？**  
A: 已支持：`inst<=0` 会自动聚类生成 3D 框。

**Q5. 多车粘连成一框？**  
A: 调小 `lidar3d.py` 中 `_AXIS_GAP_THR`（默认 1.1m）可改善。

---

## 🧑‍💻 作者与说明

本项目用于自动驾驶仿真与数据生成研究，可扩展至：
- 目标检测 / 跟踪数据集生成  
- 多模态融合与感知评估  
- 实时视觉与 LiDAR 可视化  

如使用本项目，请注明来源。
