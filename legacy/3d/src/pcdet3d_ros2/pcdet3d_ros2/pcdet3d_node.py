#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pcdet3d_node.py (Optimized, No-Tracking/No-EMA)
- stream: 不做任何 ID 维护与平滑；每帧先 DELETEALL 再发布当帧所有标记
- save  : 离线批处理 npz，走 OpenPCDet 标准数据流
- cfg   : 以 cfg_repo_root 为根，自动修正 _BASE_CONFIG_ 相对 include 路径

保留的优化：
- PointCloud2 快路径（零拷贝视图）+ 安全回退
- CUDA 预热（含 amp）
- 节流使用 time.monotonic()
- 预计算 ROI/抽样开关 + 固定步长抽样
- 参数读取统一（cfg/ckpt 为主键，仅一次兼容 config_file/model_file）
"""

import os
import time
import math
import glob
import json
import tempfile
import traceback
from collections import deque
from typing import List, Dict, Any

import numpy as np
import torch

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
)

from sensor_msgs.msg import PointCloud2, PointField
from geometry_msgs.msg import Pose, Quaternion
from visualization_msgs.msg import Marker, MarkerArray
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose
from builtin_interfaces.msg import Duration

# ---- OpenPCDet ----
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network, load_data_to_gpu
from pcdet.datasets.dataset import DatasetTemplate
try:
    from pcdet.datasets.collate_batch import collate_batch
except Exception:
    collate_batch = DatasetTemplate.collate_batch

torch.backends.cudnn.benchmark = True
torch.set_grad_enabled(False)
torch.set_num_threads(1)


# ------------------ 工具函数 ------------------

def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.w = math.cos(yaw * 0.5)
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw * 0.5)
    return q

def auto_share_config_root() -> str:
    """若未显式给出 cfg_repo_root，尝试使用包内 <share>/config"""
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory('pcdet3d_ros2')
        cand = os.path.join(share_dir, 'config')
        if os.path.isdir(cand):
            return cand
    except Exception:
        pass
    return ""

def resolve_path(repo_root: str, maybe_rel: str) -> str:
    if os.path.isabs(maybe_rel):
        return maybe_rel
    if repo_root and os.path.isdir(repo_root):
        return os.path.abspath(os.path.join(repo_root, maybe_rel))
    return os.path.abspath(maybe_rel)

def fix_and_load_cfg(cfg_abs: str, repo_root: str):
    """
    将 cfg 中常见的 _BASE_CONFIG_ 相对路径替换为以 repo_root 为根的绝对路径，
    再在 repo_root 下加载，避免后续相对 include 出问题。
    """
    assert os.path.exists(cfg_abs), f"cfg not found: {cfg_abs}"
    assert os.path.isdir(repo_root), f"repo_root not dir: {repo_root}"

    with open(cfg_abs, 'r', encoding='utf-8') as f:
        text = f.read()

    rel_token = 'cfgs/dataset_configs/kitti_dataset.yaml'
    abs_base = os.path.join(repo_root, 'cfgs', 'dataset_configs', 'kitti_dataset.yaml')
    if rel_token in text and os.path.exists(abs_base):
        text = text.replace(rel_token, os.path.abspath(abs_base))

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.yaml')
    tmp.write(text.encode('utf-8')); tmp.flush(); tmp.close()

    cwd = os.getcwd()
    try:
        os.chdir(repo_root)
        cfg_from_yaml_file(tmp.name, cfg)
    finally:
        os.chdir(cwd)
        try:
            os.unlink(tmp.name)
        except Exception:
            pass


# ------------------ PointCloud2 解析：快路径 + 回退 ------------------

def pc2_to_xyzi_fast(msg: PointCloud2) -> np.ndarray:
    """
    更快的 PointCloud2 -> (N,4)[x,y,z,i]
    - 快路径：XYZI 连续的小端 float32 + point_step=16 -> 0 拷贝 view（安全起见返回时 copy 一次）
    - 回退路径：字段乱序/非 float32 -> 保守拆列
    """
    if msg.width == 0 or msg.height == 0 or msg.point_step == 0 or len(msg.data) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    # -------- try fast path --------
    if (
        msg.point_step == 16
        and len(msg.fields) >= 4
        and all(f.datatype == PointField.FLOAT32 for f in msg.fields if f.name in ('x', 'y', 'z', 'intensity'))
    ):
        flds = {f.name: f for f in msg.fields}
        needed = ('x', 'y', 'z', 'intensity')
        if all(n in flds for n in needed):
            if flds['x'].offset == 0 and flds['y'].offset == 4 and flds['z'].offset == 8 and flds['intensity'].offset == 12:
                N = (len(msg.data) // msg.point_step)
                arr = np.frombuffer(msg.data, dtype='<f4', count=N * 4)
                pts = arr.reshape(N, 4)
                return pts.copy()  # 下游可能改数据，这里小心起见复制一次

    # -------- fallback path --------
    dtype_mappings = {
        PointField.FLOAT32: ('<f4', 4),
        PointField.FLOAT64: ('<f8', 8),
        PointField.UINT8:   ('<u1', 1),
        PointField.INT8:    ('<i1', 1),
        PointField.UINT16:  ('<u2', 2),
        PointField.INT16:   ('<i2', 2),
        PointField.UINT32:  ('<u4', 4),
        PointField.INT32:   ('<i4', 4),
    }
    fields = {f.name: f for f in msg.fields}
    buf = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)

    def _col(name: str):
        if name not in fields:
            return np.zeros(len(buf), np.float32)
        f = fields[name]
        fmt, sz = dtype_mappings[f.datatype]
        col = np.frombuffer(buf[:, f.offset:f.offset+sz].copy(), dtype=np.dtype(fmt))
        return col.astype(np.float32, copy=False)

    x = _col('x'); y = _col('y'); z = _col('z')
    i = _col('intensity') if 'intensity' in fields else np.zeros(len(buf), np.float32)
    return np.stack([x, y, z, i], axis=1)


# ------------------ 数据集封装 ------------------

class RosDemoDataset(DatasetTemplate):
    """极简数据集封装：让 OpenPCDet 的 prepare_data/processor 生效"""
    def __init__(self, cfg_obj, class_names: List[str]):
        super().__init__(dataset_cfg=cfg_obj.DATA_CONFIG, class_names=class_names, training=False)
    def __len__(self): return 1
    def __getitem__(self, index): raise NotImplementedError


# ------------------ 主节点 ------------------

class Pcdet3DNode(Node):
    def __init__(self, infer_cfg: Dict[str, Any]):
        super().__init__('pcdet3d')

        # 通用参数（保持接口），主键统一：cfg/ckpt
        self.mode: str = infer_cfg.get('mode', 'stream').lower()
        self.input_topic = infer_cfg.get('input_topic', '/pcdet3d/input')
        self.output_topic = infer_cfg.get('output_topic', '/pcdet3d/output')

        self.cfg_raw = infer_cfg.get('cfg', 'cfgs/kitti_models/pointpillar.yaml')
        self.ckpt_raw = infer_cfg.get('ckpt', 'models/pointpillar_7728.pth')
        self.cfg_repo_root = infer_cfg.get('cfg_repo_root', '')

        self.class_names = list(infer_cfg.get('class_names', ['Car', 'Pedestrian', 'Cyclist']))

        self.score_thresh = float(infer_cfg.get('score_thresh', 0.3))
        self.use_gpu = bool(infer_cfg.get('use_gpu', True)) and torch.cuda.is_available()
        self.use_amp  = bool(infer_cfg.get('use_amp', False))
        self.throttle_hz = float(infer_cfg.get('throttle_hz', 10.0))
        self.max_points = int(infer_cfg.get('max_points', 60000))
        self.viz_topk = int(infer_cfg.get('viz_topk', 50))
        self.marker_lifetime = float(infer_cfg.get('marker_lifetime', 0.2))

        # ROI（四个为 0 表示不裁剪）
        self.roi_front = float(infer_cfg.get('roi_front', infer_cfg.get('roi_front_m', 70.0)))
        self.roi_back  = float(infer_cfg.get('roi_back',  infer_cfg.get('roi_back_m', 10.0)))
        self.roi_left  = float(infer_cfg.get('roi_left',  infer_cfg.get('roi_left_m', 20.0)))
        self.roi_right = float(infer_cfg.get('roi_right', infer_cfg.get('roi_right_m', 20.0)))

        # save 模式
        self.npz_root = infer_cfg.get('npz_root', '')
        self.save_dir = infer_cfg.get('save_dir', '')
        self.save_every = int(infer_cfg.get('save_every', 1))

        self.device = torch.device('cuda:0' if self.use_gpu else 'cpu')
        self.amp_ok = self.use_gpu and self.use_amp

        # 预计算：ROI/采样开关
        self._roi_enabled = any(v > 0 for v in (self.roi_front, self.roi_back, self.roi_left, self.roi_right))
        self._cap_enabled = (self.max_points is not None) and (int(self.max_points) > 0)

        self.get_logger().info(
            f"[Cfg] input={self.input_topic}  output={self.output_topic}\n"
            f"     score_thresh={self.score_thresh}  use_gpu={self.use_gpu}  use_amp={self.use_amp}\n"
            f"     throttle_hz={self.throttle_hz}  max_points={self.max_points}  viz_topk={self.viz_topk}\n"
            f"     cfg={self.cfg_raw}\n     ckpt={self.ckpt_raw}\n"
            f"     cfg_repo_root={self.cfg_repo_root or '(auto)'}\n"
            f"     ROI: front={self.roi_front}m, back={self.roi_back}m, left={self.roi_left}m, right={self.roi_right}m"
        )

        # 构建模型/数据集
        self._build_model_and_dataset()

        if self.mode == 'stream':
            self._setup_stream()
        else:
            self.get_logger().info('[pcdet3d] save mode: process NPZ frames offline')

    # ---------- 模型 & 数据集 ----------
    def _build_model_and_dataset(self):
        if not self.cfg_repo_root:
            self.cfg_repo_root = auto_share_config_root()
        cfg_abs = resolve_path(self.cfg_repo_root, self.cfg_raw)
        ckpt_abs = resolve_path(self.cfg_repo_root, self.ckpt_raw)
        assert os.path.exists(cfg_abs), f"cfg not found: {cfg_abs}"
        assert os.path.exists(ckpt_abs), f"ckpt not found: {ckpt_abs}"

        fix_and_load_cfg(cfg_abs, self.cfg_repo_root)

        if hasattr(cfg, 'CLASS_NAMES'):
            self.class_names = list(cfg.CLASS_NAMES)

        self.dataset = RosDemoDataset(cfg_obj=cfg, class_names=self.class_names)
        model = build_network(model_cfg=cfg.MODEL, num_class=len(self.class_names), dataset=self.dataset)
        if self.use_gpu:
            model = model.cuda()
        model.eval()

        state = torch.load(ckpt_abs, map_location='cpu')
        state_dict = state.get('model_state', state)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            self.get_logger().warn(f"state_dict loaded with missing={len(missing)}, unexpected={len(unexpected)}")

        self.model = model
        self.get_logger().info("Model & dataset ready.")

        # ---------- CUDA 预热：稳定首帧 ----------
        try:
            dummy = np.zeros((64, 4), dtype=np.float32)
            batch = self._points_to_batch(dummy)
            with torch.inference_mode():
                if self.amp_ok:
                    with torch.cuda.amp.autocast():
                        _ = self.model.forward(batch)
                else:
                    _ = self.model.forward(batch)
            if self.use_gpu:
                torch.cuda.synchronize()
        except Exception as e:
            self.get_logger().warn(f"warmup skipped due to: {repr(e)}")

    # ---------- stream：无 ID 无 EMA ----------
    def _setup_stream(self):
        # 发布者：Detection3DArray 到 output_topic；MarkerArray 到 output_topic+"_markers"
        self.pub_det = self.create_publisher(Detection3DArray, self.output_topic, 10)
        self.pub_mk  = self.create_publisher(MarkerArray, self.output_topic + "_markers", 10)

        # 订阅：先 sensor，3 秒无首包回退 RELIABLE
        self._got_first = False
        self._qos_mode = 'sensor'
        self.sub_cloud = None
        self._make_subscription('sensor')
        self.create_timer(3.0, self._qos_watchdog)
        self.create_timer(2.0, lambda: (not self._got_first) and self.get_logger().warn(
            f"No PointCloud2 on '{self.input_topic}' yet..."))

        # 推理线程（回调只入队最新）
        self._queue = deque(maxlen=1)  # (header, np.ndarray[N,4])
        self._stop = False
        import threading
        self._worker = threading.Thread(target=self._infer_worker, daemon=True)
        self._worker.start()

        self._last_infer_t = 0.0  # 使用 monotonic

    def _make_subscription(self, mode: str):
        if self.sub_cloud is not None:
            self.destroy_subscription(self.sub_cloud)
            self.sub_cloud = None

        if mode == 'sensor':
            qos = qos_profile_sensor_data
        else:
            qos = QoSProfile(
                depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE
            )
        self.sub_cloud = self.create_subscription(PointCloud2, self.input_topic, self._on_cloud, qos)
        self._qos_mode = mode
        self.get_logger().info(f"[pcdet3d] subscribe '{self.input_topic}' with QoS={mode}")

    def _qos_watchdog(self):
        if not self._got_first and self._qos_mode == 'sensor':
            self.get_logger().warn(
                f"No PointCloud2 on '{self.input_topic}' yet with SENSOR QoS, switch to RELIABLE..."
            )
            self._make_subscription('reliable')

    def _on_cloud(self, msg: PointCloud2):
        self._got_first = True
        pts = pc2_to_xyzi_fast(msg)

        # ROI 裁剪（四个值同时为 0 表示不裁剪）
        if self._roi_enabled and pts.size > 0:
            x, y = pts[:, 0], pts[:, 1]
            keep = np.ones(len(pts), dtype=bool)
            if self.roi_front > 0: keep &= (x <= self.roi_front)
            if self.roi_back  > 0: keep &= (x >= -self.roi_back)
            if self.roi_left  > 0: keep &= (y <=  self.roi_left)
            if self.roi_right > 0: keep &= (y >= -self.roi_right)
            pts = pts[keep]

        # 固定步长抽样（更快更省内存）
        if self._cap_enabled and pts.shape[0] > self.max_points:
            stride = max(1, pts.shape[0] // self.max_points)
            pts = pts[::stride][:self.max_points]

        self._queue.append((msg.header, pts))

    def _points_to_batch(self, pts_xyzi: np.ndarray):
        input_dict = {'points': pts_xyzi, 'frame_id': 'ros'}
        data_dict = self.dataset.prepare_data(data_dict=input_dict)
        batch_dict = collate_batch([data_dict])
        if self.use_gpu:
            load_data_to_gpu(batch_dict)
        return batch_dict

    # ------------------ 推理线程 ------------------

    def _infer_worker(self):
        while not self._stop:
            if not self._queue:
                time.sleep(0.002)
                continue

            header, pts = self._queue.pop()

            # 节流（monotonic）
            if self.throttle_hz > 0:
                now = time.monotonic()
                min_dt = 1.0 / self.throttle_hz
                if now - self._last_infer_t < min_dt:
                    time.sleep(max(0.0, min_dt - (now - self._last_infer_t)))
                self._last_infer_t = time.monotonic()

            if pts.size == 0:
                self._publish_empty_det(header)
                self._delete_all_markers(header)
                continue

            batch = self._points_to_batch(pts)

            try:
                with torch.inference_mode():
                    if self.amp_ok:
                        with torch.cuda.amp.autocast():
                            pred_dicts, _ = self.model.forward(batch)
                    else:
                        pred_dicts, _ = self.model.forward(batch)
            except Exception as e:
                self.get_logger().error(f"inference error: {repr(e)}\n{traceback.format_exc()}")
                self._publish_empty_det(header)
                self._delete_all_markers(header)
                continue

            boxes = pred_dicts[0].get('pred_boxes', None)
            scores = pred_dicts[0].get('pred_scores', None)
            labels = pred_dicts[0].get('pred_labels', None)

            if boxes is None or scores is None:
                self._publish_empty_det(header)
                self._delete_all_markers(header)
                continue

            boxes = boxes.detach().cpu().numpy()
            scores = scores.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy() if labels is not None else np.ones((boxes.shape[0],), dtype=np.int32)

            # 过滤 & 取 topk
            keep = scores >= self.score_thresh
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if self.viz_topk > 0 and boxes.shape[0] > self.viz_topk:
                idx = np.argsort(-scores)[: self.viz_topk]
                boxes, scores, labels = boxes[idx], scores[idx], labels[idx]

            # 发布（Detection3DArray + MarkerArray，注意先 DELETEALL 再 ADD）
            self._publish_detection_array(header, boxes, scores, labels)
            self._publish_markers_simple(header, boxes, labels, scores)

    # ------------------ 发布 ------------------

    def _publish_empty_det(self, header):
        arr = Detection3DArray()
        arr.header = header
        self.pub_det.publish(arr)

    def _publish_detection_array(self, header, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray):
        det_arr = Detection3DArray(); det_arr.header = header
        for b, sc, lb in zip(boxes, scores, labels):
            x, y, z, dx, dy, dz, yaw = [float(v) for v in b.tolist()]
            det = Detection3D(); det.header = header
            center_pose = Pose()
            center_pose.position.x = x
            center_pose.position.y = y
            center_pose.position.z = z
            center_pose.orientation = yaw_to_quat(yaw)
            det.bbox.center = center_pose
            det.bbox.size.x = dx; det.bbox.size.y = dy; det.bbox.size.z = dz
            hyp = ObjectHypothesisWithPose()
            cname = self.class_names[lb - 1] if (1 <= lb <= len(self.class_names)) else str(lb)
            hyp.hypothesis.class_id = str(cname)
            hyp.hypothesis.score   = float(sc)
            det.results.append(hyp)
            det_arr.detections.append(det)
        self.pub_det.publish(det_arr)

    def _delete_all_markers(self, header):
        ma = MarkerArray()
        m = Marker()
        m.header = header
        m.ns = "pcdet3d"
        m.action = Marker.DELETEALL
        ma.markers.append(m)
        self.pub_mk.publish(ma)

    def _publish_markers_simple(self, header, boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray):
        # 先清空，再发本帧
        self._delete_all_markers(header)

        life_ns = int(max(0.0, self.marker_lifetime) * 1e9)
        ma = MarkerArray()
        for idx, (b, lb, sc) in enumerate(zip(boxes, labels, scores)):
            x, y, z, dx, dy, dz, yaw = [float(v) for v in b.tolist()]
            cname = self.class_names[lb - 1] if (1 <= lb <= len(self.class_names)) else str(lb)

            m = Marker()
            m.header = header
            m.ns = "pcdet3d"
            m.id = int(idx)           # 每帧内局部 id，下一帧会 DELETEALL 清理
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.pose = Pose()
            m.pose.position.x = x; m.pose.position.y = y; m.pose.position.z = z
            m.pose.orientation = yaw_to_quat(yaw)
            m.scale.x = dx; m.scale.y = dy; m.scale.z = dz

            cname_l = str(cname).lower()
            if 'car' in cname_l:
                m.color.r, m.color.g, m.color.b = 0.2, 0.4, 1.0
            elif 'ped' in cname_l:
                m.color.r, m.color.g, m.color.b = 0.2, 1.0, 0.2
            elif 'cycl' in cname_l or 'bicy' in cname_l:
                m.color.r, m.color.g, m.color.b = 1.0, 0.8, 0.2
            else:
                m.color.r, m.color.g, m.color.b = 1.0, 0.3, 0.3
            m.color.a = 0.7

            if life_ns > 0:
                m.lifetime = Duration(sec=life_ns // 10**9, nanosec=life_ns % 10**9)

            ma.markers.append(m)

        if ma.markers:
            self.pub_mk.publish(ma)

    # ---------- save：离线批处理 ----------
    def run_offline_npz_and_save(self):
        assert self.npz_root and self.save_dir, "save 模式需要提供 npz_root 与 save_dir"
        pat = os.path.join(self.npz_root, 'frames', '*', 'lidar_sem.npz')
        paths = sorted(glob.glob(pat))
        self.get_logger().info(f'[pcdet3d] [save] found {len(paths)} frames under {self.npz_root}')
        os.makedirs(os.path.join(self.save_dir, 'frames'), exist_ok=True)

        total = len(paths)
        for i, p in enumerate(paths):
            try:
                pts = self._load_npz_points(p)

                if self._roi_enabled and pts.size > 0:
                    x, y = pts[:, 0], pts[:, 1]
                    keep = np.ones(len(pts), dtype=bool)
                    if self.roi_front > 0: keep &= (x <= self.roi_front)
                    if self.roi_back  > 0: keep &= (x >= -self.roi_back)
                    if self.roi_left  > 0: keep &= (y <=  self.roi_left)
                    if self.roi_right > 0: keep &= (y >= -self.roi_right)
                    pts = pts[keep]

                if self._cap_enabled and pts.shape[0] > self.max_points:
                    stride = max(1, pts.shape[0] // self.max_points)
                    pts = pts[::stride][:self.max_points]

                batch = self._points_to_batch(pts)
                with torch.inference_mode():
                    if self.amp_ok:
                        with torch.cuda.amp.autocast():
                            pred_dicts, _ = self.model.forward(batch)
                    else:
                        pred_dicts, _ = self.model.forward(batch)

                boxes = pred_dicts[0].get('pred_boxes', None)
                scores = pred_dicts[0].get('pred_scores', None)
                labels = pred_dicts[0].get('pred_labels', None)

                dets = []
                if boxes is not None and scores is not None:
                    boxes = boxes.detach().cpu().numpy()
                    scores = scores.detach().cpu().numpy()
                    labels = labels.detach().cpu().numpy() if labels is not None else np.ones((boxes.shape[0],), dtype=np.int32)

                    keep = scores >= self.score_thresh
                    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                    if self.viz_topk > 0 and boxes.shape[0] > self.viz_topk:
                        idx = np.argsort(-scores)[: self.viz_topk]
                        boxes, scores, labels = boxes[idx], scores[idx], labels[idx]

                    for b, sc, lb in zip(boxes, scores, labels):
                        cname = self.class_names[lb - 1] if (1 <= lb <= len(self.class_names)) else str(lb)
                        dets.append({'class': cname, 'score': float(sc),
                                     'box': [float(x) for x in b.tolist()]})

                frame_id = os.path.basename(os.path.dirname(p))
                out_dir = os.path.join(self.save_dir, 'frames', frame_id)
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, 'det_3d.json'), 'w', encoding='utf-8') as f:
                    json.dump({'frame_id': frame_id, 'detections': dets}, f, ensure_ascii=False, indent=2)

                if (i % 50) == 0:
                    self.get_logger().info(f'[pcdet3d] [save] processed {i+1}/{total} frames')

            except Exception:
                self.get_logger().error(f'[save] {p} -> error:\n' + traceback.format_exc())

    def _load_npz_points(self, npz_path: str) -> np.ndarray:
        data = np.load(npz_path)
        pts = None
        for key in ('xyz', 'points', 'lidar', 'pc', 'pts'):
            if key in data:
                arr = np.asarray(data[key])
                pts = arr.astype(np.float32)
                break
        if pts is None:
            xs, ys, zs = data.get('x'), data.get('y'), data.get('z')
            if xs is not None and ys is not None and zs is not None:
                xs = np.asarray(xs).reshape(-1).astype(np.float32)
                ys = np.asarray(ys).reshape(-1).astype(np.float32)
                zs = np.asarray(zs).reshape(-1).astype(np.float32)
                inten = data.get('intensity')
                if inten is None:
                    inten = np.zeros_like(xs, dtype=np.float32)
                else:
                    inten = np.asarray(inten).reshape(-1).astype(np.float32)
                pts = np.stack([xs, ys, zs, inten], axis=1)
        if pts is None:
            raise ValueError('offline npz: cannot parse points (need Nx3/Nx4 or x/y/z)')
        if pts.ndim != 2 or pts.shape[1] < 3:
            raise ValueError(f'offline npz: bad shape {pts.shape}')
        if pts.shape[1] == 3:
            pts = np.concatenate([pts, np.zeros((pts.shape[0], 1), dtype=np.float32)], axis=1)
        return pts

    def destroy_node(self):
        try:
            self._stop = True
        except Exception:
            pass
        return super().destroy_node()


# ------------------ 参数桥（主键统一 + 兼容别名一次） ------------------

def build_infer_cfg_from_parameters(node: Node) -> Dict[str, Any]:
    def g(name, default):
        try:
            return node.get_parameter(name).value
        except Exception:
            return default

    # 主键：cfg/ckpt；兼容别名各一次
    cfg_file = g('cfg', None) or g('config_file', 'cfgs/kitti_models/pointpillar.yaml')
    ckpt_file = g('ckpt', None) or g('model_file', 'models/pointpillar_7728.pth')

    return dict(
        mode=g('mode', 'stream'),
        input_topic=g('input_topic', '/pcdet3d/input'),
        output_topic=g('output_topic', '/pcdet3d/output'),

        cfg=cfg_file,
        ckpt=ckpt_file,
        cfg_repo_root=g('cfg_repo_root', ''),

        class_names=g('class_names', ['Car', 'Pedestrian', 'Cyclist']),

        score_thresh=float(g('score_thresh', 0.3)),
        use_gpu=bool(g('use_gpu', True)),
        use_amp=bool(g('use_amp', False)),
        throttle_hz=float(g('throttle_hz', 10.0)),
        max_points=int(g('max_points', 60000)),
        viz_topk=int(g('viz_topk', 50)),
        marker_lifetime=float(g('marker_lifetime', 0.2)),

        roi_front=float(g('roi_front', g('roi_front_m', 70.0))),
        roi_back=float(g('roi_back',  g('roi_back_m', 10.0))),
        roi_left=float(g('roi_left',  g('roi_left_m', 20.0))),
        roi_right=float(g('roi_right', g('roi_right_m', 20.0))),

        npz_root=g('npz_root', ''),
        save_dir=g('save_dir', ''),
        save_every=int(g('save_every', 1)),
    )


def main(args=None):
    rclpy.init(args=args)
    tmp = rclpy.create_node('pcdet3d', automatically_declare_parameters_from_overrides=True)
    infer_cfg = build_infer_cfg_from_parameters(tmp)
    tmp.destroy_node()

    node = Pcdet3DNode(infer_cfg)
    if node.mode == 'save':
        node.run_offline_npz_and_save()
        node.get_logger().info('[pcdet3d] save mode done.')
        node.destroy_node()
        rclpy.shutdown()
    else:
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()

