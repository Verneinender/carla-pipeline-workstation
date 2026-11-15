# pcdet3d_ros2 — 3D LiDAR 检测（OpenPCDet · ROS2）

一个基于 **OpenPCDet** 的 ROS2 3D 检测节点，支持：
- **stream**：在线订阅 `PointCloud2` 实时推理，发布 `Detection3DArray` 和 RViz 3D 方框
- **save**：离线批处理 `.npz` 数据集，输出每帧 `det_3d.json`

> 当前版本**不包含 ID 跟踪与 EMA 平滑**，专注于稳定帧率与清晰结构。  
> RViz 中每帧先 `DELETEALL` 再 `ADD`，无跟踪时会有“刷新感”（并非 bug）。

---

## 目录结构

```
src/pcdet3d_ros2/
  ├─ pcdet3d_ros2/
  │   └─ pcdet3d_node.py          # 主节点（stream/save）
  ├─ launch/
  │   └─ pcdet3d.launch.py        # Launch（非空才覆盖 YAML）
  ├─ config/
  │   ├─ pcdet3d.params.yaml      # 参数（YAML 基线）
  │   ├─ cfgs/                    # OpenPCDet 配置
  │   │   ├─ kitti_models/pointpillar.yaml
  │   │   └─ dataset_configs/kitti_dataset.yaml
  │   └─ models/                  # 权重
  │       └─ pointpillar_7728.pth
  ├─ package.xml
  ├─ setup.py
  ├─ setup.cfg
  └─ resource/pcdet3d_ros2        # 包标识（空文件）
eval_3d.py                         # 简易 3D/BEV 指标评估脚本
```

---

## 依赖与构建

- **系统**：Ubuntu 20.04/22.04（建议）
- **ROS2**：Foxy / Humble 或兼容
- **Python**：3.8–3.10
- **Python 包**：`torch`（与 CUDA 匹配）、`numpy`、`openpcdet`（包含 pcdet）
- **ROS2 消息包**：`sensor_msgs`、`vision_msgs`、`geometry_msgs`、`visualization_msgs`（已在 package.xml 声明）

### 构建
```bash
colcon build --packages-select pcdet3d_ros2
source install/setup.bash
```

---

## 运行

### 参数优先级（非常重要）
本工程的 launch 采用 **“非空才覆盖 YAML”** 的策略：

- **YAML（`pcdet3d.params.yaml`）** —— 基线参数，通常由它生效
- **命令行传入的 Launch 参数** —— 只有当你**显式写出**时才覆盖对应键
- 未在命令行传入的键（空字符串）**不会覆盖 YAML**

### 在线推理（stream）
确保有点云话题（如 `/carla/points` 或 `/kitti/velo`）：
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py \
  mode:=stream \
  cfg_repo_root:=/ABS/PATH/TO/src/pcdet3d_ros2/config
```

可选常用覆盖：
```bash
# 例：换输入话题 + 提升阈值 + 开 AMP + 控制 FPS 与点数上限
ros2 launch pcdet3d_ros2 pcdet3d.launch.py \
  mode:=stream \
  input_topic:=/kitti/velo \
  score_thresh:=0.35 use_amp:=true throttle_hz:=12 \
  max_points:=80000 viz_topk:=80 \
  cfg_repo_root:=/ABS/PATH/TO/src/pcdet3d_ros2/config
```

### 离线批处理（save）
数据目录结构（示例）：
```
<npz_root>/
  frames/
    000000/lidar_sem.npz
    000001/lidar_sem.npz
    ...
```

运行：
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py \
  mode:=save \
  npz_root:=/ABS/PATH/TO/dataset_root \
  save_dir:=/ABS/PATH/TO/detect_root \
  cfg_repo_root:=/ABS/PATH/TO/src/pcdet3d_ros2/config
```

输出：
```
<save_dir>/frames/<frame_id>/det_3d.json
```

---

## 主要参数（YAML/命令行均可）

- **I/O**
  - `input_topic`: 订阅点云（默认 `/carla/points`）
  - `output_topic`: 发布检测（`vision_msgs/Detection3DArray`），方框在 `<output_topic>_markers`
- **模型（相对 `cfg_repo_root`）**
  - `cfg`: `cfgs/kitti_models/pointpillar.yaml`
  - `ckpt`: `models/pointpillar_7728.pth`
  - `cfg_repo_root`: 模型仓库根目录（留空将尝试包内 `<share>/config`）
- **阈值/性能**
  - `score_thresh`: 置信度阈值（如 0.3–0.5）
  - `use_gpu`: `true/false`（自动探测 CUDA）
  - `use_amp`: 半精度推理（显卡/算子支持时提速明显）
  - `throttle_hz`: 推理节流（0 表示不限速；10Hz 是平衡点）
  - `max_points`: 点数上限（固定步长抽样，稳定帧时）
  - `viz_topk`: 每帧可视框的上限
  - `marker_lifetime`: RViz Marker 的 lifetime（秒；0 表示持久直到删除）
- **ROI（单位 m；四个都为 0 表示不裁剪）**
  - `roi_front/roi_back/roi_left/roi_right`
- **离线（save）**
  - `npz_root`, `save_dir`, `save_every`（当前每帧处理一次）

---

## 消息与话题

- 订阅：`sensor_msgs/PointCloud2` @ `input_topic`
  - 支持 **快路径**：字段 `[x,y,z,intensity]` 连续 `float32`（`point_step=16`）
  - 其它布局自动走**回退解析**
- 发布：
  - `vision_msgs/Detection3DArray` @ `output_topic`
    - `Detection3D.bbox.center`（Pose，yaw→Quaternion）
    - `Detection3D.bbox.size`（dx,dy,dz）
    - `Detection3D.results[0].hypothesis.{class_id, score}`
  - `visualization_msgs/MarkerArray` @ `output_topic_markers`
    - 无跟踪设计：**每帧 `DELETEALL` -> `ADD`**

---

## 评估（eval_3d.py）

`eval_3d.py` 为一个简易 3D/BEV IoU 评估脚本，用于对齐你导出的 `det_3d.json` 与 GT。  
其默认假定：
- **GT** JSON 类似：
  ```json
  {
    "boxes": [
      { "cls": 0, "center": [x,y,z], "size":[dx,dy,dz], "yaw": 0.12 },
      ...
    ]
  }
  ```
- **Det** JSON（本工程输出）：
  ```json
  {
    "frame_id": "000123",
    "detections": [
      {"class":"Car","score":0.88,"box":[x,y,z,dx,dy,dz,yaw]},
      ...
    ]
  }
  ```

运行示例（根据脚本注释调整参数）：
```bash
python3 eval_3d.py --gt_root /path/to/gt_root --det_root /path/to/detect_root
```

---

## 主要函数（`pcdet3d_node.py` 摘要）

- `pc2_to_xyzi_fast(msg)`：**PointCloud2 快路径**（XYZI 连续 `float32` 零拷贝视图）+ 回退解析
- `fix_and_load_cfg(cfg_abs, repo_root)`：修正 OpenPCDet YAML 内 `_BASE_CONFIG_` 相对路径，并以 `repo_root` 为工作目录加载
- `RosDemoDataset`：极简数据集封装，走 OpenPCDet 的 `prepare_data/processor`
- `_build_model_and_dataset()`：加载 cfg/ckpt、构建模型、加载权重、CUDA 预热
- `_setup_stream()`：初始化发布/订阅、QoS 自适应（SENSOR→RELIABLE）、推理线程
- `_on_cloud(msg)`：点云裁剪（ROI）、固定步长抽样、入队
- `_points_to_batch(pts)`：构造 batch，调用 OpenPCDet pipeline
- `_infer_worker()`：循环出队→节流→推理→发布 Detection3D/Marker
- `_publish_detection_array(...)`：发布 `vision_msgs/Detection3DArray`
- `_publish_markers_simple(...)` / `_delete_all_markers(...)`：发布 RViz 方框（每帧清空后重发）
- `run_offline_npz_and_save()`：离线批处理 npz → `det_3d.json`
- `_load_npz_points(npz_path)`：支持 `(N,3|4)` 或 `x/y/z/(intensity)` 的多种格式
- `build_infer_cfg_from_parameters(node)`：统一参数桥接（YAML/Launch）

---

## 常见问题

- **YAML 改了输入话题但不生效？**  
  使用“非空才覆盖”的 launch：**只有你在命令行显式传入时才覆盖 YAML**。不传就以 YAML 为准。  
  查看最终值：
  ```bash
  ros2 param get /pcdet3d input_topic
  ```

- **`cfg not found` / `_BASE_CONFIG_` 找不到**  
  传 `cfg_repo_root:=/ABS/PATH/TO/src/pcdet3d_ros2/config`。节点会修正相对 include。

- **`TypeError: Cannot cast array data … to float32`（在线）**  
  点云字段非标准；节点会自动回退解析。若确认 `XYZI` 连续 `float32`（offset 0/4/8/12，`point_step=16`），可走快路径。

- **无跟踪下 RViz 方框“闪”**  
  设计取舍（每帧重画）。可适当降低 `throttle_hz`，或将 `marker_lifetime:=0`，或者仅看 `Detection3DArray`。

---

## 许可
MIT

---

## 维护者
- 修改 `package.xml` 与 `setup.py` 中的 `maintainer/maintainer_email` 为你的信息。
