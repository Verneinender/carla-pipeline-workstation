需要做的变化：仓库所有者和贡献者均有且仅有我本人，把yue相关的署名全部去掉

# Loop-Simulation: 实时 2D/3D 检测与评估系统  
[English Version](#english-version) | [中文版](#中文部分)

---

## 中文部分

### 🚗 项目简介
**Loop-Simulation** 是一个集成 **CARLA + ROS2 + OpenPCDet + YOLO** 的自动驾驶仿真与检测评估系统。  
该系统支持：
- 实时 LiDAR（点云）3D 检测；
- 实时摄像头 2D 检测；
- 离线数据集检测与评估；
- 通过 RTSP 推流和 ROS2 话题进行可视化。

项目目标是提供一个端到端的仿真检测框架，用于研究自动驾驶感知算法。

---

### 🧩 系统模块结构

```
loop-simulation/
├── 3d/                        # 3D检测模块（OpenPCDet + ROS2）
│   ├── launch/pcdet3d.launch.py
│   ├── config/pcdet3d.params.yaml
│   ├── src/pcdet3d_ros2/pcdet3d_node.py
│   └── models/pointpillar_7728.pth
│
├── 2d/                        # 2D检测与评估模块
│   ├── yolo_rtsp.py           # 实时 YOLO 检测 + RTSP 推流
│   ├── eval_2d.py             # 评估脚本（mAP/mAR）
│   └── dataset_root/          # 数据集结构
│
├── scenario/                  # 场景运行相关（CARLA Scenario Runner）
└── README_DUAL.md
```

---

### ⚙️ 环境依赖

| 组件 | 版本 |
|------|------|
| Python | 3.10 |
| ROS2 | Humble |
| CUDA | 11.8 |
| TensorRT | 8.5.3 |
| PyTorch | 2.0.1 |
| OpenPCDet | 0.6.0 |
| Ultralytics YOLO | ≥ 8.1 |

安装依赖：
```bash
conda create -n openpcdet python=3.10
conda activate openpcdet
pip install -r requirements.txt
```

---

### 🚀 使用说明

#### 🟢 运行实时 3D 检测（流模式）
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py mode:=stream
```

#### 🔵 离线检测模式
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py mode:=save   npz_root:=/path/to/npz_root   save_dir:=/path/to/save_dir
```

#### 🟡 启动 2D YOLO 检测与推流
```bash
python3 yolo_rtsp.py --mode stream   --input rtsp://127.0.0.1:8554/rgb   --model yolo_nas_s.pt --device auto --imgsz 960
```

#### 🟠 运行 2D 检测结果评估
```bash
python3 eval_2d.py   --gt-root /path/to/ground_truth   --det-root /path/to/detection_results   --out-dir ./eval_results
```

---

### 💡 特性亮点
✅ 实时 ROS2 点云检测  
✅ 支持流式与离线两种模式  
✅ 支持 YOLOv8 / YOLO-NAS 实时推流  
✅ 输出支持 COCO 格式评估  
✅ 可视化支持 RViz2 与 RTSP  
✅ 高效 GPU 推理 + AMP 优化  

---

### 🧭 参数优先级说明
参数加载优先级如下：
```
命令行参数 > launch.py 文件中的声明 > params.yaml 文件中的默认值
```
建议仅在 `.yaml` 文件中保留默认参数，将动态修改放在 `.launch.py` 中。

---

### 📊 输出
- **3D检测**：RViz2 中显示三维框（Car/Pedestrian/Cyclist）；
- **2D检测**：RTSP 流中实时显示检测结果；
- **评估输出**：生成 JSON/CSV 文件，包含 AP/mAP/mAR 指标。

---

### 👨‍💻 作者信息
**Yue Chen**  
研究生 @ TU Braunschweig  
自动驾驶与仿真系统研究  
📧 q.yue@tu-braunschweig.de  

---

### 🪪 许可证
MIT License © 2025 Yue Chen

---

# English Version

## 🚗 Overview
**Loop-Simulation** is an integrated framework combining **CARLA + ROS2 + OpenPCDet + YOLO** for autonomous driving perception.  
It supports:
- Real-time LiDAR 3D detection  
- Real-time camera 2D detection  
- Offline dataset processing and evaluation  
- RTSP and ROS2-based visualization  

---

## 🧩 Structure
```
loop-simulation/
├── 3d/                        # 3D detection (OpenPCDet + ROS2)
├── 2d/                        # 2D YOLO detection + evaluation
├── scenario/                  # Scenario Runner integration
└── README_DUAL.md
```

---

## ⚙️ Dependencies
| Component | Version |
|------------|----------|
| Python | 3.10 |
| ROS2 | Humble |
| CUDA | 11.8 |
| TensorRT | 8.5.3 |
| PyTorch | 2.0.1 |
| OpenPCDet | 0.6.0 |
| YOLO | ≥ 8.1 |

Install:
```bash
conda create -n openpcdet python=3.10
conda activate openpcdet
pip install -r requirements.txt
```

---

## 🚀 Usage

#### 🟢 Real-time 3D Detection
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py mode:=stream
```

#### 🔵 Offline Detection
```bash
ros2 launch pcdet3d_ros2 pcdet3d.launch.py mode:=save   npz_root:=/path/to/npz_root   save_dir:=/path/to/save_dir
```

#### 🟡 YOLO RTSP Stream
```bash
python3 yolo_rtsp.py --mode stream   --input rtsp://127.0.0.1:8554/rgb   --model yolo_nas_s.pt --device auto --imgsz 960
```

#### 🟠 2D Evaluation
```bash
python3 eval_2d.py   --gt-root /path/to/ground_truth   --det-root /path/to/detection_results   --out-dir ./eval_results
```

---

## 💡 Highlights
✅ Real-time ROS2 LiDAR detection  
✅ Dual-mode (stream/offline) operation  
✅ YOLOv8 / YOLO-NAS RTSP streaming  
✅ COCO-format result evaluation  
✅ RViz2 + RTSP visualization  
✅ AMP-accelerated GPU inference  

---

## 🧭 Parameter Priority
```
Command line args > launch.py > params.yaml
```
Keep defaults in YAML; modify runtime parameters in `launch.py`.

---

## 📊 Outputs
- **3D Detection:** 3D bounding boxes visualized in RViz2  
- **2D Detection:** Real-time RTSP output  
- **Evaluation:** JSON/CSV reports with AP/mAP/mAR  

---

## 👨‍💻 Author
**Yue Chen**  
M.Sc. Candidate @ TU Braunschweig  
Autonomous Driving & Simulation Systems  
📧 q.yue@tu-braunschweig.de  

---

## 🪪 License
MIT License © 2025 Yue Chen
