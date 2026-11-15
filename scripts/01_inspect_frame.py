#!/usr/bin/env python3
"""把一帧采集结果画出来：左边是 RGB + 2D 真值框，右边是点云鸟瞰图 + 3D 真值框。

用法：
    python scripts/01_inspect_frame.py data/run01 200          # 画第 200 帧
    python scripts/01_inspect_frame.py data/run01 --stats      # 只打印整段数据的统计

"看一眼数据"是检查标签质量最便宜的办法：数字对不对很难凭空判断，
但框画歪了、漏了、套错了目标，一眼就能看出来。
"""
import argparse
import json
import math
import os
from collections import Counter

import cv2
import numpy as np

CLASS_NAMES = {0: "vehicle", 1: "bicycle", 2: "motorcycle"}


def frame_dir(root: str, idx: int) -> str:
    return os.path.join(root, "frames", f"{idx:06d}")


def draw_2d(root: str, idx: int) -> np.ndarray:
    """RGB 图 + COCO 格式的 2D 框。COCO 的 bbox 是 [左上角 x, 左上角 y, 宽, 高]。"""
    d = frame_dir(root, idx)
    img = cv2.imread(os.path.join(d, "rgb.png"))
    with open(os.path.join(d, "gt_2d_coco.json"), encoding="utf-8") as f:
        gt = json.load(f)
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = f'{CLASS_NAMES.get(a["category_id"], "?")} {a["depth_est"]:.0f}m'
        cv2.putText(img, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(img, f"frame {idx:06d}  2D GT: {len(gt['annotations'])} boxes", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def draw_bev(root: str, idx: int, size: int = 540, x_range=(-10.0, 70.0), y_range=(-40.0, 40.0)) -> np.ndarray:
    """鸟瞰图（Bird's-Eye View）：从正上方往下看，丢掉高度 z。

    数据里的坐标是 ROS 的 base_link 约定：x 朝前、y 朝左、z 朝上，原点在自车上。
    画图时让"前方"朝上：图像的行对应 x（越远越靠上），列对应 y（左边在图的左侧）。
    """
    d = frame_dir(root, idx)
    xyz = np.load(os.path.join(d, "lidar_sem.npz"))["xyz"]
    with open(os.path.join(d, "gt_3d.json"), encoding="utf-8") as f:
        boxes = json.load(f)["boxes"]

    scale = size / (x_range[1] - x_range[0])  # 像素 / 米

    def to_px(x, y):
        col = (y_range[1] - y) * scale
        row = (x_range[1] - x) * scale
        return col, row

    bev = np.zeros((size, size, 3), np.uint8)
    cols, rows = to_px(xyz[:, 0], xyz[:, 1])
    ok = (cols >= 0) & (cols < size) & (rows >= 0) & (rows < size)
    bev[rows[ok].astype(int), cols[ok].astype(int)] = (150, 150, 150)

    # 自车位置
    c0, r0 = to_px(0.0, 0.0)
    cv2.drawMarker(bev, (int(c0), int(r0)), (0, 0, 255), cv2.MARKER_TRIANGLE_UP, 12, 2)

    for b in boxes:
        cx, cy, _ = b["center"]
        length, width, _ = b["size"]
        yaw = b["yaw"]
        # 框的四个角：先在框自己的坐标系里写出来，再旋转 yaw、平移到中心
        corners = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                            [-length / 2, -width / 2], [-length / 2, width / 2]])
        rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        world = corners @ rot.T + np.array([cx, cy])
        pts = np.array([to_px(x, y) for x, y in world], dtype=np.int32)
        cv2.polylines(bev, [pts], True, (0, 255, 0), 1)
        # 用一条短线标出框的"车头"方向
        head = np.array([cx, cy]) + rot @ np.array([length / 2, 0.0])
        cv2.line(bev, tuple(map(int, to_px(cx, cy))), tuple(map(int, to_px(*head))), (0, 255, 255), 1)

    cv2.putText(bev, f"BEV  3D GT: {len(boxes)} boxes  {len(xyz)} pts", (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return bev


def print_stats(root: str) -> None:
    frames = sorted(os.listdir(os.path.join(root, "frames")))
    n2d, n3d, cls2d, keys3d, pts = [], [], Counter(), Counter(), []
    for name in frames:
        d = os.path.join(root, "frames", name)
        with open(os.path.join(d, "gt_2d_coco.json"), encoding="utf-8") as f:
            anns = json.load(f)["annotations"]
        n2d.append(len(anns))
        cls2d.update(a["category_id"] for a in anns)
        p3 = os.path.join(d, "gt_3d.json")
        if os.path.exists(p3):
            with open(p3, encoding="utf-8") as f:
                boxes = json.load(f)["boxes"]
            n3d.append(len(boxes))
            for b in boxes:
                keys3d.update(b.keys())
            pts.append(len(np.load(os.path.join(d, "lidar_sem.npz"))["xyz"]))
    print(f"帧数              : {len(frames)}")
    print(f"每帧 2D 框         : 平均 {np.mean(n2d):.1f}，最少 {min(n2d)}，最多 {max(n2d)}")
    print(f"2D 类别计数        : { {CLASS_NAMES.get(k, k): v for k, v in sorted(cls2d.items())} }")
    if n3d:
        print(f"每帧 3D 框         : 平均 {np.mean(n3d):.1f}，最少 {min(n3d)}，最多 {max(n3d)}")
        print(f"3D 框里出现的字段   : {dict(keys3d)}")
        print(f"每帧点数           : 平均 {np.mean(pts):.0f}")
    print(f"npz 里保存的数组    : {list(np.load(os.path.join(root, 'frames', frames[0], 'lidar_sem.npz')).keys())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="数据根目录，例如 data/run01")
    ap.add_argument("frame", nargs="?", type=int, default=0)
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--out", default="", help="输出图片路径；默认写到 <root>/inspect_<帧号>.png")
    args = ap.parse_args()

    if args.stats:
        print_stats(args.root)
        return

    left = draw_2d(args.root, args.frame)
    right = draw_bev(args.root, args.frame, size=left.shape[0])
    out = args.out or os.path.join(args.root, f"inspect_{args.frame:06d}.png")
    cv2.imwrite(out, np.hstack([left, right]))
    print("已保存:", out)


if __name__ == "__main__":
    main()
