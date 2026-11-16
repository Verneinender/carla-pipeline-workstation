"""把一段采集（sequence）导出成一个"控制目录"：几段控制视频 + manifest.json + 两份模型输入模板。

    <out>/
      rgb.mp4 depth.mp4 semantic.mp4 instance.mp4 edge.mp4 [blur.mp4]
      manifest.json                  帧映射、源数据摘要、每个视频的生成参数和编码参数
      cosmos_transfer2_5_spec.json   Cosmos Transfer2.5 的 controlnet spec 模板（未在模型上验证）
      cosmos_transfer1.toml          Cosmos Transfer1（CARLA 示例客户端）的配置模板（未在模型上验证）

核心约束：帧一一对应。视频第 k 帧 = 数据帧 frames[k]，其中 frames = start, start+stride, …（共 num_frames 个）。
不做帧率重采样：数据是 20 fps，Transfer2.5 的基准是 16 fps，20→16 不是整数比，重采样要么丢帧要么重复帧，
生成视频的第 k 帧就不再对应某个确定的真值帧。帧率只是写进容器的元数据（播放快慢），可以随意设；
manifest 里同时记录每帧的仿真时间 time_s 和视频时间 k/fps，两者的换算一目了然。

纯计算（plan_frames / build_frame_map / compute_controls / build_manifest / 模板）与文件 I/O（export_sequence）分开。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from capture.dataset import SequenceReader

from . import controls as C
from .video import DEFAULT_CRF, DEFAULT_PIX_FMT, DEFAULT_PRESET, VideoWriter

MANIFEST_VERSION = 1
ALL_CONTROLS = ("rgb", "depth", "semantic", "instance", "edge", "blur")
DEFAULT_CONTROLS = ("rgb", "depth", "semantic", "instance", "edge")   # blur 默认不导出：模型可以自己现算
TEMPLATE_NOTE = "模板未在模型上验证（template not validated on a model）"


@dataclass
class ControlParams:
    """各控制信号的生成参数。默认值与 CARLA 官方 carla_cosmos_gen.py 一致（边缘的灰度转换除外，见 controls.edge_control）。"""
    depth_near_m: float = C.DEPTH_NEAR_M
    depth_far_m: float = C.DEPTH_FAR_M
    edge_keep_tags: Tuple[int, ...] = C.OFFICIAL_CANNY_TAGS
    edge_gaussian_ksize: Tuple[int, int] = C.EDGE_GAUSSIAN_KSIZE
    edge_gaussian_sigma: float = C.EDGE_GAUSSIAN_SIGMA
    edge_canny_low: int = C.EDGE_CANNY_LOW
    edge_canny_high: int = C.EDGE_CANNY_HIGH
    blur_sigma_px: float = C.BLUR_SIGMA_PX

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ControlParams":
        d = dict(d)
        for key in ("edge_keep_tags", "edge_gaussian_ksize"):
            if key in d:
                d[key] = tuple(d[key])
        return cls(**d)


def control_generators(params: ControlParams) -> Dict[str, Dict[str, Any]]:
    """每种控制的生成方式与参数，写进 manifest。"""
    return {
        "rgb": {"method": "原始 RGB 渲染"},
        "depth": {"method": "log + invert, 8-bit gray (= carla_cosmos_gen.depth_to_log_grayscale)",
                  "near_m": params.depth_near_m, "far_m": params.depth_far_m,
                  "formula": "gray = floor((1 - (ln clip(d) - ln near) / (ln far - ln near)) * 255)",
                  "inverse": "conditioning.controls.depth_from_control（取量化区间中点）"},
        "semantic": {"method": "CARLA CityScapes palette (LibCarla CityScapesPalette.h)",
                     "palette_rgb": C.CITYSCAPES_PALETTE_RGB.tolist(),
                     "inverse": "最近调色板颜色 → 语义标签"},
        "instance": {"method": "按 track_id 着色：hue = frac(track_id * 0.618…)，S = 1，V ∈ {1.0, 0.7}；背景黑色",
                     "background": "black",
                     "inverse": "在该帧 labels 的 track 中找最近颜色"},
        "edge": {"method": "GaussianBlur → 只保留 keep_tags 的像素 → BGR2GRAY → Canny（= masked_edges_from_semseg）",
                 "keep_tags": list(params.edge_keep_tags), "gaussian_ksize": list(params.edge_gaussian_ksize),
                 "gaussian_sigma": params.edge_gaussian_sigma,
                 "canny_low": params.edge_canny_low, "canny_high": params.edge_canny_high},
        "blur": {"method": "GaussianBlur（近似，不复现 Transfer 的 vis 预设）", "sigma_px": params.blur_sigma_px},
    }


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

def plan_frames(available: Sequence[int], start: int = 0, num_frames: Optional[int] = None,
                stride: int = 1) -> List[int]:
    """选出要导出的数据帧号：start, start+stride, start+2·stride, …，共 num_frames 个（None = 直到数据末尾）。

    要求每个被选中的帧号都存在于 available 里；缺帧时报错而不是悄悄跳过——跳过会让视频第 k 帧对应的数据帧
    与"start + k·stride"的约定不符。
    """
    if stride < 1:
        raise ValueError(f"stride 必须 ≥ 1，得到 {stride}")
    avail = set(int(i) for i in available)
    if not avail:
        raise ValueError("数据里没有帧")
    last = max(avail)
    if num_frames is None:
        frames = list(range(start, last + 1, stride))
    else:
        if num_frames < 1:
            raise ValueError(f"num_frames 必须 ≥ 1，得到 {num_frames}")
        frames = [start + k * stride for k in range(num_frames)]
    missing = [f for f in frames if f not in avail]
    if missing or not frames:
        raise ValueError(f"数据里缺少这些帧：{missing[:10]}{'…' if len(missing) > 10 else ''}"
                         f"（数据帧号范围 {min(avail)}–{last}）")
    return frames


def build_frame_map(data_frames: Sequence[int], time_s: Sequence[float], fps: float) -> List[Dict[str, Any]]:
    """视频帧 ↔ 数据帧的对照表。video_time_s 是播放这一帧的时刻（k / fps），time_s 是仿真时间。"""
    return [{"video_frame": k, "data_frame": int(f), "labels": f"labels/{int(f):06d}.json",
             "time_s": float(t), "video_time_s": k / float(fps)}
            for k, (f, t) in enumerate(zip(data_frames, time_s))]


def source_summary(meta: Dict[str, Any], root: str) -> Dict[str, Any]:
    """manifest 里的源数据摘要。"""
    cfg = meta.get("config", {})
    scn = meta.get("scenario")
    return {
        "path": os.path.abspath(root),
        "format_version": meta.get("format_version"),
        "name": meta.get("name"),
        "map": meta.get("map"),
        "seed": cfg.get("seed"),
        "weather_config": cfg.get("weather"),
        "weather": meta.get("weather"),
        "fixed_delta_s": meta.get("fixed_delta_s"),
        "frames_total": meta.get("frames"),
        "code_commit": meta.get("code_commit"),
        "scenario": None if scn is None else {
            "xosc": scn.get("xosc"), "xosc_sha256": scn.get("xosc_sha256"), "name": scn.get("name"),
            "params": scn.get("params"), "end_frame": scn.get("end_frame"), "end_reason": scn.get("end_reason"),
        },
    }


def compute_controls(bgr: np.ndarray, depth_m: np.ndarray, tags: np.ndarray, track_id: np.ndarray,
                     params: ControlParams, which: Sequence[str],
                     size_wh: Optional[Tuple[int, int]] = None) -> Dict[str, np.ndarray]:
    """一帧的全部控制图（字典：控制名 → 图）。输入是源分辨率的数据，size_wh 给定时先缩放源数据。"""
    bgr, depth_m, tags, track_id = C.resize_sources(bgr, depth_m, tags, track_id, size_wh)
    out: Dict[str, np.ndarray] = {}
    for name in which:
        if name == "rgb":
            out[name] = bgr
        elif name == "depth":
            out[name] = C.depth_control(depth_m, params.depth_near_m, params.depth_far_m)
        elif name == "semantic":
            out[name] = C.semantic_control(tags)
        elif name == "instance":
            out[name] = C.instance_control(track_id)
        elif name == "edge":
            out[name] = C.edge_control(bgr, tags, params.edge_keep_tags, params.edge_gaussian_ksize,
                                       params.edge_gaussian_sigma, params.edge_canny_low, params.edge_canny_high)
        elif name == "blur":
            out[name] = C.blur_control(bgr, params.blur_sigma_px)
        else:
            raise ValueError(f"未知的控制：{name}（可选 {ALL_CONTROLS}）")
    return out


def transfer2_5_spec(name: str, files: Dict[str, str]) -> Dict[str, Any]:
    """Cosmos Transfer2.5 的推理参数（controlnet spec）模板。

    字段名按官方 docs/inference.md 和 assets/robot_example/multicontrol/robot_multicontrol_spec.json 核对：
    name、prompt / prompt_path、video_path、guidance，控制键 edge / depth / seg / vis，各含 control_path、control_weight。
    - 官方的参数模型是 pydantic、extra="forbid"：多一个键就报错，所以 JSON 里不能放注释键，"未验证"的说明写在 manifest 里。
    - 相对路径以 spec 文件所在目录为准（官方加载时 os.chdir 到 spec 的目录），所以直接写文件名。
    - 权重取官方 multicontrol 示例的值（depth 1.0、edge 0.2、seg 1.0），只作起点；多控制时模型会把权重归一到和 ≤ 1。
    - seg 指向 semantic.mp4：与 CARLA 官方示例一致。Transfer2.5 训练时的 seg 控制是 SAM2 实例掩码 + 随机颜色，
      所以 instance.mp4 也是候选，哪个效果更好需要在模型上试。
    """
    spec: Dict[str, Any] = {"name": name, "prompt": "<PROMPT: 描述想要的天气、光照、外观>",
                            "video_path": files["rgb"], "guidance": 3}
    if "depth" in files:
        spec["depth"] = {"control_path": files["depth"], "control_weight": 1.0}
    if "edge" in files:
        spec["edge"] = {"control_path": files["edge"], "control_weight": 0.2}
    if "semantic" in files:
        spec["seg"] = {"control_path": files["semantic"], "control_weight": 1.0}
    if "blur" in files:
        spec["vis"] = {"control_path": files["blur"], "control_weight": 0.5}
    return spec


def transfer1_toml(files: Dict[str, str]) -> str:
    """Cosmos Transfer1 的配置模板，结构照抄 CARLA 示例 example_data/prompts/rain.toml（字段名逐个核对过）。"""
    lines = [
        f"# {TEMPLATE_NOTE}",
        "# 结构照抄 CARLA 0.9.16 PythonAPI/examples/nvidia/cosmos/client/example_data/prompts/rain.toml，",
        "# 由 cosmos_client.py 读取。路径相对于运行 cosmos_client.py 时的当前目录，必要时改成绝对路径。",
        "# 注意：官方导出的视频是 24 fps、1920×1080；本目录的视频保持数据原帧率，不做重采样。",
        'prompt = "<PROMPT: 描述想要的天气、光照、外观>"',
        f'input_video_path = "{files["rgb"]}"',
        "",
        'negative_prompt = "<NEGATIVE PROMPT>"',
        "num_steps = 35",
        "guidance = 7.0",
        "sigma_max = 78",
        'blur_strength = "medium"',
        "seed = 1024",
        "",
    ]
    if "edge" in files:
        lines += ["[edge]", f'input_control = "{files["edge"]}"', "control_weight = 0.5", ""]
    if "semantic" in files:
        lines += ["[seg]", f'input_control = "{files["semantic"]}"', "control_weight = 0.9", ""]
    if "depth" in files:
        lines += ["# 示例里 depth 默认关闭，权重 0.1", "#[depth]", f'#input_control = "{files["depth"]}"',
                  "#control_weight = 0.1", ""]
    if "blur" in files:
        lines += ["[vis]", f'input_control = "{files["blur"]}"', "control_weight = 0.3", ""]
    else:
        lines += ["#[vis]", "#control_weight = 0.3", ""]
    return "\n".join(lines)


def build_manifest(*, source: Dict[str, Any], frame_map: List[Dict[str, Any]], start: int, stride: int,
                   fps: float, source_size: Tuple[int, int], size: Tuple[int, int],
                   intrinsics: np.ndarray, params: ControlParams, videos: Dict[str, Dict[str, Any]],
                   templates: Dict[str, str]) -> Dict[str, Any]:
    gens = control_generators(params)
    return {
        "manifest_version": MANIFEST_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "frames": {"start": start, "stride": stride, "count": len(frame_map),
                   "note": "视频第 k 帧 = 数据帧 start + k·stride；不做帧率重采样",
                   "map": frame_map},
        "video": {"width": size[0], "height": size[1], "fps": fps,
                  "source_size": list(source_size), "resized": tuple(size) != tuple(source_size),
                  "resize_interpolation": None if tuple(size) == tuple(source_size) else
                  {"rgb": "area/linear", "depth/semantic/instance": "nearest", "edge": "recomputed at target size"}},
        "camera": {"intrinsics": np.asarray(intrinsics).tolist(),
                   "note": "已按输出分辨率缩放（像素角点约定）"},
        "controls": {name: dict(v, generator=gens[name]) for name, v in videos.items()},
        "templates": {"files": templates, "validated_on_model": False, "note": TEMPLATE_NOTE},
    }


# ---------------------------------------------------------------------------
# 文件 I/O
# ---------------------------------------------------------------------------

def export_sequence(src: str, out_dir: str, *, start: int = 0, num_frames: Optional[int] = None, stride: int = 1,
                    fps: Optional[float] = None, crf: int = DEFAULT_CRF, preset: str = DEFAULT_PRESET,
                    pix_fmt: str = DEFAULT_PIX_FMT, size: Optional[Tuple[int, int]] = None,
                    controls: Sequence[str] = DEFAULT_CONTROLS, params: Optional[ControlParams] = None,
                    write_templates: bool = True, progress: bool = False) -> Dict[str, Any]:
    """导出一段数据，返回写好的 manifest（也写到 out_dir/manifest.json）。

    fps 默认用数据本身的帧率（1 / fixed_delta_s），这样视频播放时间等于仿真时间；
    要喂给以 16 fps 为基准的模型时可以传 16，只改元数据，不改帧。
    所有视频在同一个循环里逐帧写（每种控制一个 ffmpeg 进程），每帧只读一次源数据。
    """
    params = params or ControlParams()
    controls = list(dict.fromkeys(controls))   # 去重并保持顺序
    if "rgb" not in controls:
        controls.insert(0, "rgb")              # 模板里的 video_path 需要它，而且它是所有控制的参照
    reader = SequenceReader(src)
    if fps is None:
        fps = 1.0 / float(reader.meta["fixed_delta_s"])
    frames = plan_frames(reader.indices, start, num_frames, stride)
    src_wh = (int(reader.meta["camera"]["width"]), int(reader.meta["camera"]["height"]))
    out_wh = tuple(size) if size is not None else src_wh

    os.makedirs(out_dir, exist_ok=True)
    files = {name: f"{name}.mp4" for name in controls}
    writers = {name: VideoWriter(os.path.join(out_dir, files[name]), fps, crf=crf, preset=preset, pix_fmt=pix_fmt)
               for name in controls}
    times = []
    try:
        for k, idx in enumerate(frames):
            frame = reader.load_frame(idx)
            times.append(frame.record["time_s"])
            track = reader.track_id_image(frame)
            imgs = compute_controls(frame.rgb, frame.depth_m, frame.semantic, track, params, controls,
                                    None if size is None else out_wh)
            for name, img in imgs.items():
                writers[name].write(img)
            if progress and (k % 20 == 0 or k == len(frames) - 1):
                print(f"  帧 {k + 1}/{len(frames)}（数据帧 {idx}）", flush=True)
    finally:
        for w in writers.values():
            w.close()

    videos = {}
    for name in controls:
        path = os.path.join(out_dir, files[name])
        videos[name] = {"file": files[name], "frames": writers[name].frames_written,
                        "bytes": os.path.getsize(path), "encoding": writers[name].params}

    templates: Dict[str, str] = {}
    if write_templates:
        spec_name = "cosmos_transfer2_5_spec.json"
        with open(os.path.join(out_dir, spec_name), "w", encoding="utf-8") as f:
            json.dump(transfer2_5_spec(os.path.basename(os.path.normpath(out_dir)), files), f,
                      ensure_ascii=False, indent=2)
        toml_name = "cosmos_transfer1.toml"
        with open(os.path.join(out_dir, toml_name), "w", encoding="utf-8") as f:
            f.write(transfer1_toml(files))
        templates = {"cosmos_transfer2_5": spec_name, "cosmos_transfer1": toml_name}

    manifest = build_manifest(
        source=source_summary(reader.meta, src), frame_map=build_frame_map(frames, times, fps),
        start=frames[0], stride=stride, fps=fps, source_size=src_wh, size=out_wh,
        intrinsics=C.scale_intrinsics(reader.intrinsics, src_wh, out_wh), params=params,
        videos=videos, templates=templates)
    manifest["control_params"] = asdict(params)
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def load_manifest(out_dir: str) -> Dict[str, Any]:
    with open(os.path.join(out_dir, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)
