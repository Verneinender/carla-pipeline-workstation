#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolo_rtsp.py — 在线监控/离线导出二合一：
  --mode stream : 订阅 RTSP/视频 -> YOLO -> RTSP 推流 (固定 20 FPS，默认 autoplay)
  --mode save   : 遍历本地数据集 -> YOLO -> 保存 det_2d_coco.json（可选 det_vis.png）
  
  python3 yolo_rtsp.py --mode stream --input rtsp://127.0.0.1:8554/rgb

  python3 yolo_rtsp.py --mode save --data-in /path/DATA_IN --data-out /path/DATA_OUT --save-detect

改动要点：
- RTSP 输出工厂 set_shared(False)（更稳）。
- x264enc 增加 bframes=0；仍用 tune=zerolatency。
- CUDA 上尝试半精度（half=True），不支持自动回退。
- resize 统一使用 INTER_AREA（更优的下采样）。
- 抓帧线程 + 单帧队列（len=1）保留，永远取最新帧。
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
# OpenCV FFmpeg 后端：强制 TCP & 缩短阻塞
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|max_delay;500000|stimeout;5000000"
)

import cv2
import gi
import time
import json
import argparse
import threading
import subprocess
from collections import deque
from typing import List, Dict, Tuple
import numpy as np

import torch
from ultralytics import YOLO, NAS

print("CUDA 是否可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    try:
        print("当前设备:", torch.cuda.get_device_name(0))
    except Exception:
        pass

gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GstRtspServer, GLib

Gst.init(None)

FPS_OUT = 20

VEHICLE_ALIASES = {"car", "truck", "bus", "train", "van"}
BICYCLE_ALIASES = {"bicycle"}
MOTOR_ALIASES   = {"motorcycle"}
CATEGORY_MAP = {"vehicle": 0, "bicycle": 1, "motorcycle": 2}
CATEGORIES_COCO = [
    {"id": 0, "name": "vehicle"},
    {"id": 1, "name": "bicycle"},
    {"id": 2, "name": "motorcycle"},
]


def even_size(w: int, h: int) -> Tuple[int, int]:
    if w % 2 != 0: w -= 1
    if h % 2 != 0: h -= 1
    return max(2, w), max(2, h)

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def classify_ultralytics_name(name: str):
    n = name.lower().strip()
    if n in VEHICLE_ALIASES:  return "vehicle"
    if n in BICYCLE_ALIASES:  return "bicycle"
    if n in MOTOR_ALIASES:    return "motorcycle"
    return None

def draw_boxes(bgr: np.ndarray, dets: List[Dict]):
    for d in dets:
        x, y, w, h = d["bbox"]
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + w)), int(round(y + h))
        cid = int(d["category_id"])
        if cid == 0: color, name = (0, 255, 0), "vehicle"
        elif cid == 1: color, name = (255, 0, 0), "bicycle"
        else: color, name = (0, 128, 255), "motorcycle"
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
        cv2.putText(bgr, f"{name} {d['score']:.2f}", (x1, max(0, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return bgr

def make_model(model_path: str, device: str = "auto"):
    use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
    # Ultralytics: YOLOv8 / NAS 二者皆可
    if model_path.lower().endswith(".pt") and "nas" in os.path.basename(model_path).lower():
        model = NAS(model_path)
    else:
        model = YOLO(model_path)
    if use_cuda:
        try:
            # 优先整个模型 half（YOLOv8 支持；NAS 若不支持会在 predict 里回退）
            model.model.half()
        except Exception:
            pass
        model = model.to("cuda")
    return model

def run_ultra_infer(model, image_bgr: np.ndarray, imgsz: int, conf_thres: float) -> List[Dict]:
    """
    推理并返回标准 det 列表（像素坐标）。CUDA 上尝试半精度，不支持则自动回退。
    """
    use_half = torch.cuda.is_available()
    try:
        results = model.predict(
            image_bgr, imgsz=imgsz, conf=conf_thres, verbose=False,
            half=use_half  # YOLOv8 支持；NAS 若不接受该参数会抛 TypeError
        )[0]
    except TypeError:
        results = model.predict(
            image_bgr, imgsz=imgsz, conf=conf_thres, verbose=False
        )[0]

    H, W = image_bgr.shape[:2]
    dets = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(float, box.xyxy[0])
        cls_id = int(box.cls[0]); conf = float(box.conf[0])
        try:
            name = str(model.names[cls_id])
        except Exception:
            name = ""
        cat = classify_ultralytics_name(name)
        if cat is None:
            continue
        x1c, y1c = max(0.0, x1), max(0.0, y1)
        x2c, y2c = min(W - 1.0, x2), min(H - 1.0, y2)
        w = max(0.0, x2c - x1c); h = max(0.0, y2c - y1c)
        if w <= 0 or h <= 0:
            continue
        dets.append({"category_id": CATEGORY_MAP[cat], "bbox": [x1c, y1c, w, h], "score": conf})
    return dets

def normalize_rtsp_url(url: str) -> str:
    if url.startswith("rtsp://0.0.0.0"):
        return url.replace("rtsp://0.0.0.0", "rtsp://localhost", 1)
    return url


# 抓帧线程：单帧队列（len=1），永远取最新帧
class Grabber:
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.q = deque(maxlen=1)
        self.running = False
        self.t = None
    def start(self):
        self.running = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self
    def _loop(self):
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01); continue
            self.q.append(frame)
    def read_latest(self):
        if not self.q: return None
        return self.q.pop()
    def stop(self):
        self.running = False
        if self.t is not None:
            try: self.t.join(timeout=1.0)
            except Exception: pass
        try: self.cap.release()
        except Exception: pass


def stream_mode(args):
    # 打开输入（优先 FFmpeg 后端，强制 TCP）
    if args.input:
        input_url = normalize_rtsp_url(args.input)
        cap = cv2.VideoCapture(input_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(input_url)
        if not cap.isOpened():
            print(f"❌ 无法打开 RTSP 源: {input_url}")
            return
    else:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"❌ 无法打开视频文件: {args.video}")
            return

    width_in  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 960
    height_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540
    if args.scale and 0 < args.scale < 1:
        width  = int(width_in * args.scale); height = int(height_in * args.scale)
    else:
        width, height = width_in, height_in
    width, height = even_size(width, height)

    model = make_model(args.model, args.device)

    server = GstRtspServer.RTSPServer()
    server.set_service(str(args.out_port))
    mounts = server.get_mount_points()
    factory = GstRtspServer.RTSPMediaFactory()
    # 更稳：多订阅者互不影响
    factory.set_shared(False)

    # x264 设置：低延迟 + bframes=0
    factory.set_launch(
        "( appsrc name=mysource is-live=true format=3 ! "
        "videoconvert ! video/x-raw,format=I420 ! "
        "x264enc tune=zerolatency speed-preset=veryfast bitrate=2000 bframes=0 ! "
        "rtph264pay name=pay0 pt=96 )"
    )

    appsrc_holder = {'appsrc': None}
    def on_media_configure(factory, media):
        pipeline = media.get_element()
        appsrc = pipeline.get_by_name("mysource")
        caps = Gst.Caps.from_string(
            f"video/x-raw,format=BGR,width={width},height={height},framerate={FPS_OUT}/1"
        )
        appsrc.set_property("caps", caps)
        appsrc.set_property("format", Gst.Format.TIME)
        appsrc.set_property("is-live", True)
        appsrc.set_property("do-timestamp", True)
        appsrc_holder['appsrc'] = appsrc

    factory.connect("media-configure", on_media_configure)
    mounts.add_factory("/detect", factory)
    server.attach(None)

    rtsp_url = f"rtsp://localhost:{args.out_port}/detect"
    print(f"📡 RTSP 输出地址: {rtsp_url}")

    player_proc = None
    if args.autoplay:
        try:
            player_proc = subprocess.Popen(
                [args.player, "-rtsp_transport", "tcp", rtsp_url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            print("[AutoPlay] 播放器已启动")
        except Exception as e:
            print("[AutoPlay] 启动失败：", e)

    grabber = Grabber(cap).start()
    loop = GLib.MainLoop()
    frame_index = 0
    frame_interval = 1.0 / FPS_OUT
    running = True

    def push_loop():
        nonlocal frame_index, running
        try:
            while running:
                t0 = time.time()
                frame = grabber.read_latest()
                if frame is None:
                    time.sleep(0.005); continue

                if (frame.shape[1], frame.shape[0]) != (width, height):
                    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

                dets = run_ultra_infer(model, frame, imgsz=args.imgsz, conf_thres=args.conf_thres)
                dets = [d for d in dets if (d["bbox"][2] >= args.min_box_side and d["bbox"][3] >= args.min_box_side)]

                vis = frame.copy()
                draw_boxes(vis, dets)

                if appsrc_holder['appsrc'] is not None:
                    data = vis.tobytes()
                    buf = Gst.Buffer.new_allocate(None, len(data), None)
                    buf.fill(0, data)
                    timestamp = Gst.util_uint64_scale(frame_index, Gst.SECOND, FPS_OUT)
                    buf.pts = buf.dts = timestamp
                    buf.duration = Gst.util_uint64_scale(1, Gst.SECOND, FPS_OUT)
                    appsrc_holder['appsrc'].emit("push-buffer", buf)

                frame_index += 1
                elapsed = time.time() - t0
                to_sleep = frame_interval - elapsed
                if to_sleep > 0: time.sleep(to_sleep)
        finally:
            grabber.stop()
            try: loop.quit()
            except Exception: pass

    worker = threading.Thread(target=push_loop, daemon=True)
    worker.start()
    try:
        loop.run()
    except KeyboardInterrupt:
        pass
    finally:
        running = False
        try: worker.join(timeout=2.0)
        except Exception: pass
        if player_proc is not None:
            try: player_proc.terminate()
            except Exception: pass
        print("✅ STREAM 退出")


def save_mode(args):
    data_in = os.path.abspath(args.data_in)
    data_out = os.path.abspath(args.data_out)
    frames_in = os.path.join(data_in, "frames")
    if not os.path.isdir(frames_in):
        print(f"❌ 输入目录不存在或无 frames/：{frames_in}"); return
    ensure_dir(data_out)
    frames_out_root = os.path.join(data_out, "frames"); ensure_dir(frames_out_root)

    model = make_model(args.model, args.device)

    subdirs = [d for d in os.listdir(frames_in) if d.isdigit()]
    subdirs.sort(key=lambda s: int(s))
    if not subdirs:
        print(f"❌ 未找到任何帧目录：{frames_in}/000000 等"); return

    det_index_path = os.path.join(data_out, "det_index.csv")
    with open(det_index_path, "w") as f:
        f.write("frame_idx,timestamp_ns\n")

    total = len(subdirs); t0_all = time.time()
    for k, sd in enumerate(subdirs, 1):
        in_dir = os.path.join(frames_in, sd)
        rgb_path = os.path.join(in_dir, "rgb.png")
        if not os.path.isfile(rgb_path):
            print(f"[跳过] 缺少 rgb.png: {in_dir}"); continue
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if img is None:
            print(f"[跳过] 读取失败: {rgb_path}"); continue

        H, W = img.shape[:2]
        dets = run_ultra_infer(model, img, imgsz=args.imgsz, conf_thres=args.conf_thres)
        dets = [d for d in dets if (d["bbox"][2] >= args.min_box_side and d["bbox"][3] >= args.min_box_side)]

        out_dir = os.path.join(frames_out_root, sd); ensure_dir(out_dir)
        coco = {
            "image": {"width": int(W), "height": int(H)},
            "categories": CATEGORIES_COCO,
            "annotations": [
                {"category_id": int(d["category_id"]),
                 "bbox": [float(d["bbox"][0]), float(d["bbox"][1]), float(d["bbox"][2]), float(d["bbox"][3])],
                 "score": float(d["score"]), "id": -1}
                for d in dets
            ]
        }
        with open(os.path.join(out_dir, "det_2d_coco.json"), "w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False, indent=2)

        if args.save_detect:
            vis = img.copy(); draw_boxes(vis, dets)
            cv2.imwrite(os.path.join(out_dir, "det_vis.png"), vis)

        with open(det_index_path, "a") as f:
            f.write(f"{int(sd)},{time.time_ns()}\n")

        if k % 50 == 0 or k == total:
            spent = time.time() - t0_all
            print(f"[{k}/{total}] 已处理 {k} 帧，用时 {spent:.1f}s")

    print(f"✅ SAVE 完成：输入={data_in}  输出={data_out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', type=str, required=True, choices=['stream', 'save'])
    ap.add_argument('--model', type=str, default='yolo_nas_s.pt')
    ap.add_argument('--device', type=str, default='auto', choices=['auto','cuda','cpu'])
    ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--conf-thres', type=float, default=0.4)
    ap.add_argument('--min-box-side', type=int, default=5)

    g_stream = ap.add_argument_group('stream')
    src = g_stream.add_mutually_exclusive_group()
    src.add_argument('--input', type=str, help='RTSP 输入（不要用 0.0.0.0）')
    src.add_argument('--video', type=str, help='本地视频')
    g_stream.add_argument('--out-port', type=int, default=8555)
    g_stream.add_argument('--scale', type=float, default=1.0)
    g_stream.add_argument('--autoplay', action='store_true', default=True)
    g_stream.add_argument('--no-autoplay', action='store_false', dest='autoplay')
    g_stream.add_argument('--player', type=str, default='ffplay')

    g_save = ap.add_argument_group('save')
    g_save.add_argument('--data-in', type=str)
    g_save.add_argument('--data-out', type=str)
    g_save.add_argument('--save-detect', action='store_true')

    args = ap.parse_args()
    if args.mode == 'stream':
        if not args.input and not args.video:
            ap.error("stream 模式需要 --input 或 --video 其一。")
        stream_mode(args)
    else:
        if not args.data_in or not args.data_out:
            ap.error("save 模式需要 --data-in 与 --data-out。")
        save_mode(args)

if __name__ == '__main__':
    main()

