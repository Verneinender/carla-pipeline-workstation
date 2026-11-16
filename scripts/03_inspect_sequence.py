#!/usr/bin/env python3
"""把一段（或几段）采集的各种模态画成一张对照图，用来肉眼检查数据。

用法：
    python scripts/03_inspect_sequence.py data/step3/clear_a --frames 50 120 190
    python scripts/03_inspect_sequence.py data/step3/clear_a data/step3/rain data/step3/night --frames 120

每一行是一帧，四列依次是：
    RGB        原始彩色图
    RGB + 真值  3D 线框（彩色）和可见 2D 框（白色）
    深度        伪彩色，对数刻度，近处暖色
    实例分割    每个交通参与者一种颜色

给多个目录时，每个目录的每一帧各占一行，适合对比"同一帧、不同天气"。

所有内容都是从磁盘上的文件重新读出来画的，所以这张图同时验证了数据格式本身：
如果保存或读取时弄错了通道顺序、坐标约定，线框就不会落在车上。
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from capture.dataset import SequenceReader
from capture.visualize import colorize_depth, colorize_instances, draw_labels


def _put_fitted_text(img: np.ndarray, text: str, row: int) -> None:
    """在图像左上角第 row 行写字；字太宽时按比例缩小字号，保证整行落在图像宽度之内。"""
    font, thickness, scale = cv2.FONT_HERSHEY_SIMPLEX, 2, 0.55
    width = cv2.getTextSize(text, font, scale, thickness)[0][0]
    if width > img.shape[1] - 16:
        scale *= (img.shape[1] - 16) / width
    cv2.putText(img, text, (8, 22 + row * 22), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_row(reader: SequenceReader, index: int, tile_width: int) -> np.ndarray:
    frame = reader.load_frame(index)
    record = frame.record
    overlay = draw_labels(frame.rgb, frame.labels, np.array(record["camera_world"]),
                          np.array(record["ego_world"]), reader.intrinsics)
    tiles = [frame.rgb, overlay, colorize_depth(frame.depth_m), 
             # 用 track_id 上色：同一个目标在不同运行、不同天气下颜色相同
             colorize_instances(frame.semantic, reader.track_id_image(frame))]
    scale = tile_width / tiles[0].shape[1]
    # INTER_AREA 适合缩小图像：对原图的像素块取平均，细线不会消失
    tiles = [cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in tiles]
    visible = sum(1 for d in frame.labels if d["visible_px"])
    # 标题分两行写，避免一行太长被小图宽度截断：
    #   第一行：这段数据是什么（场景模式用 xosc 文件名，否则用配置名——几段场景数据的配置名都一样，分不清）
    #   第二行：帧号、时间、可见标注数、场景状态
    scenario = reader.meta.get("scenario")          # 版本 1 的数据经 reader 补齐后为 None
    title = os.path.splitext(scenario["xosc"])[0] if scenario else reader.meta["name"]
    detail = f'frame {index}  t={record["time_s"]:.2f}s  visible {visible}'
    if record.get("scenario_status"):              # 场景模式：顺带显示行为树状态
        detail += f'  {record["scenario_status"]}'
    for row, text in enumerate((title, detail)):
        _put_fitted_text(tiles[0], text, row)
    return np.hstack(tiles)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="一个或多个数据目录")
    ap.add_argument("--frames", type=int, nargs="+", default=None, help="要画的帧号；默认取四分之一、一半、四分之三处")
    ap.add_argument("--tile-width", type=int, default=480, help="每个小图的宽度（像素）")
    ap.add_argument("--out", default="", help="输出图片路径；默认写到第一个目录下的 inspect.png")
    args = ap.parse_args()

    rows = []
    for root in args.roots:
        reader = SequenceReader(root)
        frames = args.frames or [len(reader) // 4, len(reader) // 2, 3 * len(reader) // 4]
        rows.extend(render_row(reader, i, args.tile_width) for i in frames)
    out = args.out or os.path.join(args.roots[0], "inspect.png")
    cv2.imwrite(out, np.vstack(rows))
    print("已保存:", out)


if __name__ == "__main__":
    main()
