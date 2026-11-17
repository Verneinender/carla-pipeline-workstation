#!/usr/bin/env python3
"""从一段场景数据导出一帧，作为步骤 6a 练习（notebooks/06a_diffusion_controlnet.ipynb）的输入。不需要 CARLA 服务器。

用法：
    python scripts/06a_export_frame.py data/scn/final/cut_in_0000 --zip
    python scripts/06a_export_frame.py data/scn/final/cut_in_0000 --frame 40 --out /tmp/f40

默认帧：conditioning.jobs.scene_window 选出的中心帧，即场景参与者（切入车等）在画面中可见时离自车最近的那一帧——
步骤 6 交给 Cosmos 的 93 帧窗口就是围绕这一帧选的，所以 notebook 里练习用的这一帧在 Cosmos 的控制视频里也有。

输出（默认 data/sd_basics/<场景名>_f<帧号 6 位>/）：
    rgb.png             原始渲染（1280×720；PNG 文件里是标准的 RGB 顺序，见下）
    depth_m.npy         米制深度，float32，H×W（到相机平面的距离，CARLA 量程上限 1000 米 = 天空）
    depth_log.png       depth_control(depth_m)：对数、反相（近亮远暗）的 8 位灰度——与 Cosmos 拿到的深度控制同一算法
    edge_masked.png     edge_control 默认参数：按语义类别掩蔽后的 Canny——与 Cosmos 拿到的边缘控制同一算法
    semantic.png        semantic_control：CARLA 的 CityScapes 调色板彩色分割
    semantic_tags.png   语义标签编号，uint8 单通道（0–28，含义见 capture/classes.py）
    meta.json           场景名、帧号、仿真时间、目标距离、每个文件用到的函数与参数、生成时间
--zip 时另外写 <输出目录的上一级>/inputs_<场景名>.zip（默认即 data/sd_basics/inputs_<场景名>.zip），
zip 里文件平铺、没有目录层级，notebook 解压到任意目录都能直接读。

同源保证（这是这个脚本存在的意义）：读取用 SequenceReader.load_frame，控制图用 conditioning.export.compute_controls
加默认的 ControlParams()——与 conditioning.jobs.ensure_controls → export_sequence 生成 Cosmos 控制视频时调用的是
同一个函数、同一组参数、同一份源数据。区别只在最后一步：视频经过 yuv420p / crf 12 有损编码，这里存的是无损 PNG。

通道顺序：项目内部的彩色图一律是 OpenCV 的 BGR 数组；cv2.imwrite 会把 BGR 数组写成标准 RGB 顺序的 PNG，
所以直接 imwrite 即可，PIL / matplotlib 读出来颜色就是对的（不要先自己翻转，否则会翻两次）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from capture.dataset import SequenceReader
from conditioning.export import ControlParams, compute_controls, control_generators
from conditioning.jobs import scene_window

# 写进 zip 的文件（顺序即 meta.json 里 files 的顺序）
FILES = ("rgb.png", "depth_m.npy", "depth_log.png", "edge_masked.png", "semantic.png", "semantic_tags.png",
         "meta.json")


def pick_target(meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """要报距离的场景实体：优先 role = cutter（切入车），没有就取第一个非自车实体；不是场景模式时返回 None。"""
    scenario = meta.get("scenario") or {}
    entities = [e for e in scenario.get("entities", []) if int(e["track_id"]) != 0]   # track_id 0 是自车
    if not entities:
        return None
    for e in entities:
        if e.get("role") == "cutter":
            return e
    return entities[0]


def target_label(record: Dict[str, Any], track_id: int) -> Optional[Dict[str, Any]]:
    """这一帧 labels 里该 track 的条目；超出 max_label_distance_m 等原因不在列表里时为 None。"""
    for obj in record.get("labels", []):
        if obj.get("track_id") == track_id:
            return obj
    return None


def write_png(path: str, img: np.ndarray) -> None:
    # cv2.imwrite 失败时只返回 False 不抛异常，这里显式检查，免得写出一个缺文件的 zip
    if not cv2.imwrite(path, img):
        raise IOError(f"写入失败：{path}")


def export_frame(src: str, out_dir: str, frame_index: int, window: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """导出一帧，返回写好的 meta（也写到 out_dir/meta.json）。"""
    reader = SequenceReader(src)
    if frame_index not in reader.indices:
        raise ValueError(f"{src} 里没有第 {frame_index} 帧（帧号范围 {reader.indices[0]}–{reader.indices[-1]}）")
    params = ControlParams()                                  # 默认参数 = ensure_controls 导出 Cosmos 控制视频时的参数
    frame = reader.load_frame(frame_index)                    # rgb: BGR uint8；depth_m: float32 米；semantic: uint8 标签
    track = reader.track_id_image(frame)                      # compute_controls 的接口需要；这里不导出 instance
    imgs = compute_controls(frame.rgb, frame.depth_m, frame.semantic, track, params,
                            ("rgb", "depth", "semantic", "edge"), size_wh=None)

    os.makedirs(out_dir, exist_ok=True)
    write_png(os.path.join(out_dir, "rgb.png"), imgs["rgb"])                    # BGR 数组 → 标准 RGB PNG
    np.save(os.path.join(out_dir, "depth_m.npy"), frame.depth_m.astype(np.float32))
    write_png(os.path.join(out_dir, "depth_log.png"), imgs["depth"])            # 单通道 uint8
    write_png(os.path.join(out_dir, "edge_masked.png"), imgs["edge"])           # 单通道 uint8，0 / 255
    write_png(os.path.join(out_dir, "semantic.png"), imgs["semantic"])          # BGR 数组 → 标准 RGB PNG
    write_png(os.path.join(out_dir, "semantic_tags.png"), frame.semantic.astype(np.uint8))

    scene = os.path.basename(os.path.normpath(src))
    target = pick_target(reader.meta)
    target_info = None
    if target is not None:
        lab = target_label(frame.record, int(target["track_id"]))
        target_info = {"role": target.get("role"), "track_id": int(target["track_id"]),
                       "type_id": target.get("type_id"),
                       "distance_m": None if lab is None else float(lab["distance"]),
                       "visible_px": None if lab is None else int(lab.get("visible_px") or 0),
                       "note": "distance_m = 框中心到自车原点的水平距离（labels[*].distance）；不在 labels 里时为 null"}
    gens = control_generators(params)
    h, w = frame.depth_m.shape
    edge = imgs["edge"]
    meta: Dict[str, Any] = {
        "scene": scene,
        "source": os.path.abspath(src),
        "frame": int(frame_index),
        "time_s": float(frame.record["time_s"]),
        "width": int(w), "height": int(h),
        "target": target_info,
        # Cosmos 控制视频里的对应帧：视频第 k 帧 = 数据帧 window.start + k（conditioning/jobs.py）
        "cosmos_window": None if window is None else {
            "start": int(window["start"]), "num_frames": int(window["num_frames"]),
            "center_frame": int(window["center_frame"]), "rule": window["rule"],
            "video_frame": (int(frame_index) - int(window["start"])
                            if window["start"] <= frame_index < window["start"] + window["num_frames"] else None)},
        "files": {
            "rgb.png": {"function": "SequenceReader.load_frame（原始渲染）", "format": "PNG，RGB 顺序，uint8，H×W×3"},
            "depth_m.npy": {"function": "SequenceReader.load_frame → capture.decode.decode_depth",
                            "format": "float32，H×W，米（到相机平面的距离）"},
            "depth_log.png": {"function": "conditioning.controls.depth_control", "generator": gens["depth"],
                              "format": "PNG，灰度 uint8，H×W"},
            "edge_masked.png": {"function": "conditioning.controls.edge_control", "generator": gens["edge"],
                                "format": "PNG，灰度 uint8，0 / 255"},
            "semantic.png": {"function": "conditioning.controls.semantic_control",
                             "generator": {k: v for k, v in gens["semantic"].items() if k != "palette_rgb"},
                             "format": "PNG，RGB 顺序，uint8，H×W×3"},
            "semantic_tags.png": {"function": "SequenceReader.load_frame → capture.decode.decode_instance",
                                  "format": "PNG，灰度 uint8，CARLA 0.9.16 语义标签 0–28"},
        },
        "control_params": asdict(params),
        "same_source_note": "控制图由 conditioning.export.compute_controls + 默认 ControlParams 计算，"
                            "与 Cosmos 控制视频（export_sequence）同一函数、同一参数；视频另有 yuv420p/crf 12 的有损编码",
        "stats": {"edge_pixel_fraction": float((edge > 0).mean()),
                  "depth_m_min": float(frame.depth_m.min()), "depth_m_max": float(frame.depth_m.max())},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def make_zip(out_dir: str, zip_path: str) -> List[str]:
    """把导出的文件平铺打进 zip（arcname 只用文件名，不带目录）。PNG 本身已压缩，deflate 主要压 depth_m.npy。"""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in FILES:
            zf.write(os.path.join(out_dir, name), arcname=name)
        return zf.namelist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="场景数据目录，例如 data/scn/final/cut_in_0000")
    ap.add_argument("--frame", type=int, default=None, help="数据帧号；默认 = scene_window 的中心帧（目标可见时最近）")
    ap.add_argument("--out", default=None, help="输出目录；默认 data/sd_basics/<场景名>_f<帧号 6 位>")
    ap.add_argument("--zip", action="store_true", help="另外打包成 <输出目录的上一级>/inputs_<场景名>.zip（平铺）")
    args = ap.parse_args()

    scene = os.path.basename(os.path.normpath(args.src))
    # 窗口信息总是尽量算出来写进 meta（告诉用户这一帧在 Cosmos 控制视频里是第几帧）；
    # 不是场景模式时算不出窗口，此时必须显式给 --frame
    try:
        window = scene_window(args.src)
    except ValueError as exc:
        if args.frame is None:
            print(f"错误：选不出默认帧（{exc}），请用 --frame 指定", file=sys.stderr)
            return 2
        window = None
    frame_index = int(window["center_frame"]) if args.frame is None else args.frame
    out_dir = args.out or os.path.join("data", "sd_basics", f"{scene}_f{frame_index:06d}")

    meta = export_frame(args.src, out_dir, frame_index, window)
    t = meta["target"]
    dist = "-" if not t or t["distance_m"] is None else f"{t['distance_m']:.2f} m"
    print(f"{scene} 第 {frame_index} 帧（t = {meta['time_s']:.2f} s）→ {out_dir}")
    if window is not None:
        k = meta["cosmos_window"]["video_frame"]
        where = f"这一帧是控制视频第 {k} 帧" if k is not None else "这一帧不在窗口内（Cosmos 控制视频里没有它）"
        print(f"  Cosmos 窗口 [{window['start']}, {window['start'] + window['num_frames'] - 1}]，"
              f"中心帧 {window['center_frame']}（{window['rule']}）；{where}")
    if t:
        print(f"  目标 {t['role']}（track {t['track_id']}）距离 {dist}，可见像素 {t['visible_px']}")
    print(f"  边缘像素占比 {meta['stats']['edge_pixel_fraction'] * 100:.2f}%")
    if args.zip:
        zip_path = os.path.join(os.path.dirname(os.path.abspath(out_dir)), f"inputs_{scene}.zip")
        names = make_zip(out_dir, zip_path)
        print(f"  打包：{zip_path}（{len(names)} 个文件，{os.path.getsize(zip_path) / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
