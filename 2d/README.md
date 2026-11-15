# 2D 检测与评估使用手册

本手册涵盖两个脚本，**先**介绍在线/离线 2D 检测脚本 `yolo_rtsp.py`，**再**介绍离线评估脚本 `eval_2d.py`。

---

## 一、yolo_rtsp.py —— 2D 检测（RTSP 直播 / 离线导出）

### 功能概述
- **stream 模式**：从 RTSP/本地视频读取图像 → YOLO 推理 → 叠加可视化 → **RTSP 推流输出**（默认 20 FPS，可自动拉流播放）。
- **save 模式**：从离线数据集读取 `frames/*/rgb.png` → YOLO 推理 → 将检测以 **COCO 风格 JSON** 保存（可选保存可视化 PNG）。

支持 **Ultralytics YOLOv8 / YOLO-NAS**（通过模型文件名自动识别）；若在 CUDA 上运行，会尝试 **half**（半精度）推理（不支持时自动回退）。

**类别与 ID 映射**（与评估脚本保持一致）：
- `vehicle` → 0（包含 car/train/bus/truck/van）
- `bicycle` → 1
- `motorcycle` → 2

### 依赖
- Python 3.8+
- `ultralytics`（含 YOLOv8 与 NAS）、`torch`（与 CUDA 匹配）、`opencv-python`（带 FFmpeg）、`gi`（PyGObject / GStreamer）
- 系统需安装 **GStreamer**（用于 RTSP 推流，Ubuntu 可通过 `sudo apt install gstreamer1.0-*`）

### 常用参数
```bash
python3 yolo_rtsp.py --mode {stream|save} [通用项] [stream项/save项]
```

#### 通用项
- `--model`：模型路径，默认 `yolo_nas_s.pt`
- `--device`：`auto|cuda|cpu`，默认 `auto`
- `--imgsz`：推理尺寸，默认 `960`
- `--conf-thres`：置信度阈值，默认 `0.4`
- `--min-box-side`：最小框边长（像素）过滤，默认 `5`

#### stream 模式项
- `--input`：RTSP 输入 URL（**不要**写成 `rtsp://0.0.0.0/...`，脚本会自动纠正为 localhost）
- `--video`：本地视频路径（与 `--input` 二选一）
- `--out-port`：RTSP 输出端口，默认 `8555`
- `--scale`：输入等比缩放（0~1），默认 `1.0`
- `--autoplay/--no-autoplay`：是否自动启动播放器（默认开）
- `--player`：播放器命令，默认 `ffplay`

> 输出 RTSP 路径为：`rtsp://localhost:<out-port>/detect`，例：`rtsp://localhost:8555/detect`

#### save 模式项
- `--data-in`：输入数据根，要求存在 `frames/<idx>/rgb.png`
- `--data-out`：输出根目录（将创建 `frames/<idx>/det_2d_coco.json` 等）
- `--save-detect`：同时保存叠加框的可视化图片 `det_vis.png`

### 典型用法

#### 1) 直播检测与推流
```bash
# RTSP 输入 → YOLO → RTSP 输出（端口 8555）
python3 yolo_rtsp.py --mode stream \
  --input rtsp://127.0.0.1:8554/rgb \
  --model yolo_nas_s.pt --device auto --imgsz 960 --conf-thres 0.4 \
  --out-port 8555 --autoplay
```

#### 2) 读取本地视频并推流
```bash
python3 yolo_rtsp.py --mode stream \
  --video /path/to/demo.mp4 \
  --model yolov8n.pt --device cuda --imgsz 960 \
  --out-port 8555 --no-autoplay
# 用 ffplay 播放：
ffplay -rtsp_transport tcp rtsp://localhost:8555/detect
```

#### 3) 批量离线导出
目录要求：
```
DATA_IN/
  frames/000000/rgb.png
  frames/000001/rgb.png
  ...
```
运行：
```bash
python3 yolo_rtsp.py --mode save \
  --data-in  /path/to/DATA_IN \
  --data-out /path/to/DATA_OUT \
  --model yolov8s.pt --device cuda --imgsz 960 --conf-thres 0.4 \
  --save-detect
```
输出示例：
```
DATA_OUT/
  det_index.csv
  frames/000000/det_2d_coco.json
  frames/000000/det_vis.png         # 若 --save-detect
  frames/000001/det_2d_coco.json
  ...
```

### 输出格式（COCO 风格，简化版）
每帧 JSON：`frames/<idx>/det_2d_coco.json`
```json
{
  "image": {"width": 1920, "height": 1080},
  "categories": [
    {"id": 0, "name": "vehicle"},
    {"id": 1, "name": "bicycle"},
    {"id": 2, "name": "motorcycle"}
  ],
  "annotations": [
    {"category_id": 0, "bbox": [x, y, w, h], "score": 0.88, "id": -1}
  ]
}
```

### 性能与稳定性建议
- CUDA + half 精度（YOLOv8/NAS 支持）可提速；若异常会自动回退。
- `--scale` 可降低输入尺寸，提升 FPS。
- 推流用 `x264enc` 的 `tune=zerolatency speed-preset=veryfast bframes=0`，适合低延迟；若带宽足可提高 `bitrate`。
- 抓帧线程使用单帧队列：永远取最新帧，避免积压延迟。
- OpenCV RTSP 建议使用 `cv2.CAP_FFMPEG` 并强制 `rtsp_transport=tcp`。

### 常见问题
- **无法打开 RTSP**：确认地址正确、网络可达；尝试 `ffplay -rtsp_transport tcp <url>` 单独播放。
- **颜色偏差**：脚本以 BGR 为主，如果你接入其它可视化管线，请注意通道顺序。
- **类别不一致**：请确保模型类别名称能被 `classify_ultralytics_name()` 映射到三类之一。

---

## 二、eval_2d.py —— 离线评估（COCO 风格 AP/AR）

### 功能概述
- 对离线保存的 2D 检测结果进行评估（COCO 风格多阈值 AP/AR）。
- 按帧索引对齐 GT 与 DET：`<root>/frames/<idx>/xxx.json`。

### 依赖
- Python 3.8+
- `numpy`、`argparse`、`json` 等标准库

### 数据布局与文件命名
```
GT_ROOT/
  frames/<frame_idx>/
    rgb.png                 # 可有可无，与评估无关
    gt_2d_coco.json         # 或 ann_2d_coco.json（默认优先 gt_2d_coco.json）

DET_ROOT/
  frames/<frame_idx>/
    det_2d_coco.json        # 由 yolo_rtsp.py --mode save 导出
```

> 若 GT 不叫 `gt_2d_coco.json`，可用 `--gt-name` 指定文件名；若设置为默认且文件不存在，会自动回退到 `ann_2d_coco.json`。

### 类别与 ID（需与检测端一致）
- 0: vehicle
- 1: bicycle
- 2: motorcycle

### 运行示例
```bash
# 全 COCO 风格（IoU 阈值 0.50:0.95, step=0.05）
python3 eval_2d.py \
  --gt-root  /path/to/GT_ROOT \
  --det-root /path/to/DET_ROOT \
  --out-dir  /path/to/EVAL_OUT

# 只看 AP@0.50 与 AP@0.75
python3 eval_2d.py \
  --gt-root  /path/to/GT_ROOT \
  --det-root /path/to/DET_ROOT \
  --out-dir  /path/to/EVAL_OUT \
  --no-coco
```

### 关键参数
- `--gt-root/--det-root`：GT 与检测结果的根目录（都应含 `frames/<idx>/...`）
- `--gt-name`：GT 文件名（默认 `gt_2d_coco.json`，若不存在自动回退 `ann_2d_coco.json`）
- `--det-name`：DET 文件名（默认 `det_2d_coco.json`）
- `--min-side-gt/--min-side-det`：过滤过小框（像素）
- `--coco/--no-coco`：是否使用 COCO 风格 10 个 IoU 阈值；默认 **开启**

### 评估输出
- 终端打印总览（mAP/mAR/AP50/AP75）与 **每类**（AP/AR/TP/FP/FN）
- 写入 `--out-dir`：
  - `summary.json`：包含 `mAP`、`AP50`、`AP75`、以及各 IoU 阈值下各类的详细指标
  - `per_threshold.csv`：每个 IoU 阈值的 mAP/mAR 与各类 AP/AR（方便画图或对比）

### 指标说明（简化 COCO）
- **AP（Average Precision）**：按 score 排序构造 PR 曲线后求面积；COCO 风格为多个 IoU 阈值下的平均。
- **AR（Average Recall）**：此实现中取最终召回（也可扩展为不同 recall 点的平均）。
- **TP/FP/FN**：在指定 IoU 阈值下，按贪心匹配统计。

### 常见问题
- **找不到公共帧**：确认 `GT_ROOT/DET_ROOT` 下均有 `frames/<idx>/...`，且命名一致（如 `000000`）。
- **类别不匹配**：GT 与 DET 的 `category_id` 必须在 `{0,1,2}` 之内。
- **框坐标系**：评估脚本使用 `[x,y,w,h]`（左上角、宽高），与检测端输出一致。

---

## 版本对齐建议
- **检测**与**评估**必须使用同一套类别映射与标注规范（同一个 `CATEGORY_MAP`）。
- 若你替换了模型或类别，更新 `yolo_rtsp.py` 中 `classify_ultralytics_name()` 和 `CATEGORY_MAP`，同时在评估脚本中同步。

---

## 许可
MIT
