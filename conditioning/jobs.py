"""Cosmos Transfer2.5 零样本推理的"任务包"（路线图步骤 6）：把一段场景数据变成可以直接交给官方推理脚本的目录。

    <out>/
      _controls/<场景>/               93 帧窗口的控制视频（同一场景的所有变体共用这一份，不重复编码）
        rgb.mp4 depth.mp4 semantic.mp4 instance.mp4 edge.mp4 manifest.json
      <场景>__<变体>/                  一个任务 = 一个场景 × 一种外观变体（提示词）
        job.json                       帧号映射、窗口、提示词、seed、每个 spec 的预期输出路径
        spec_edge.json                 官方 examples/inference.py 的输入（-i），每种控制组合一个
        spec_depth.json  spec_seg.json  spec_edge_depth_seg.json

几个决定（依据见 conditioning/jobs.py 的报告与 cloud/README.md）：

1. 帧不重采样，原样取连续 93 帧。官方推理按 93 帧一个 chunk 生成（InferenceArguments.num_video_frames_per_chunk
   默认 93）；输入正好 93 帧时只生成一个 chunk，没有 chunk 之间的接缝，输出帧数也等于输入帧数
   （inference_pipeline.py 最后把结果裁回 num_total_frames）。于是生成视频第 k 帧 = 数据帧 start + k，标签一一对应。
   数据是 20 fps，模型训练用 16 fps：同样 93 帧，模型"以为"是 5.8 秒、实际是 4.65 秒，相当于 0.8 倍慢放，
   每帧之间的运动比训练数据小，对生成是温和的偏差，换来的是严格的帧对应。
2. 窗口：以"场景参与者在画面中可见（visible_px > 0）时离自车最近的那一帧"为中心。最近的时刻目标在画面里最大、
   交互最强（插入、刹停、横穿），也是步骤 7 检查"标签还成不成立"最有信息量的时刻。只看可见帧是因为实测
   cut_in_0001 的全程最近点（3.7 米）出现在 cutter 与自车并排、相机看不到它的时候，以它为中心的窗口对评估没有价值。
   目标全程不可见时退回到"所有帧里最近"（fallback），并在 job.json 里标出来。
   越界时把窗口夹到数据范围内；数据不足 93 帧直接报错，不补帧——补出来的帧没有对应的真值。
3. spec 的字段名、相对路径规则按官方代码核对（cosmos_transfer2/config.py 的 InferenceArguments，extra="forbid"：
   多一个键就报错）。相对路径以 spec 文件所在目录为基准（官方 _from_file 先 os.chdir 到 spec 的目录再校验路径）。
4. 标签永远从数据集取：job.json 只记录帧号，不从生成视频反解任何东西。

纯函数（不 import carla / torch）与文件 I/O（scene_records / scene_window / ensure_controls / build_job）分开。
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

JOB_VERSION = 1
NUM_FRAMES = 93          # 官方一个 chunk 的帧数（num_video_frames_per_chunk 的默认值）
DEFAULT_SEED = 2025      # 官方 InferenceArguments.seed 的默认值；写死在 spec 里，换机器也能复现
DEFAULT_GUIDANCE = 3     # 官方所有示例 spec 都用 3（取值范围 0–7 的整数）
CONTROLS_DIRNAME = "_controls"

# 控制组合：组合名 → {spec 里的控制键: 控制目录里的视频名（不含 .mp4）}。
# 控制键只能是官方的 edge / depth / seg / vis。
# seg 默认指向 semantic.mp4（CityScapes 调色板，覆盖全画面）；seg_instance 是候选：官方训练时 seg 控制是
# "每个物体一个随机颜色、没有物体的地方黑色"（datasets/augmentors/seg.py 的 segmentation_color_mask），
# 形式上更像 instance.mp4，但 instance.mp4 只给车和人上色、道路建筑全黑。哪个更好要在模型上试。
COMBOS: Dict[str, Dict[str, str]] = {
    "edge": {"edge": "edge"},
    "depth": {"depth": "depth"},
    "seg": {"seg": "semantic"},
    "edge_depth_seg": {"edge": "edge", "depth": "depth", "seg": "semantic"},
    "seg_instance": {"seg": "instance"},
}
DEFAULT_COMBOS = ("edge", "depth", "seg", "edge_depth_seg")
# 每个控制的权重都取 1.0：与官方 car_example（驾驶场景）的单控制和多控制 spec 一致。
# 多控制时官方会把权重归一到和 ≤ 1（ControlConfig.control_weight 的说明），所以三个 1.0 = 各占 1/3。
CONTROL_WEIGHT = 1.0
# 导出时需要的视频：rgb 是 spec 的 video_path（必需），其余是各组合要用的控制
EXPORT_CONTROLS = ("rgb", "depth", "semantic", "instance", "edge")

_DASHCAM = ("A realistic dashcam video recorded from a forward-facing camera mounted behind the windshield of a car "
            "driving through a modern city. The camera is fixed to the car and looks straight ahead along the road. "
            "The street is a paved urban road with painted lane markings, curbs, sidewalks, street lamps, traffic "
            "signs and trees on both sides, lined with buildings that have glass and concrete facades. Other cars "
            "share the road, and pedestrians may walk on the sidewalks or cross the street. ")
_REALISM = ("The footage looks like real camera footage: realistic textures, materials, reflections and lighting, "
            "smooth steady motion, consistent object shapes, and no visual artifacts.")

# 外观变体：变体名 → 英文提示词（每条少于 300 词）。可以直接往字典里加新的变体。
# 只描述天气、光照和外观，不描述具体的车和人：几何由控制视频决定，提示词里多写一辆车反而可能让模型凭空画出来，
# 那辆车在数据集里没有标签。
PROMPTS: Dict[str, str] = {
    "clear_noon": _DASHCAM + (
        "It is a clear sunny day around noon. Bright overhead sunlight casts short, sharp shadows under the cars and "
        "trees, the sky is clear blue, the asphalt is dry, and the colors are natural and well saturated. " + _REALISM),
    "heavy_rain": _DASHCAM + (
        "It is raining heavily on a dark overcast afternoon. The sky is covered by thick gray clouds, rain falls "
        "steadily, and the asphalt is soaked and glossy, with puddles that reflect the buildings, vehicles and "
        "lights. Tires throw up spray, distant buildings fade into mist, and the colors are muted and cool. "
        + _REALISM),
    "night": _DASHCAM + (
        "It is night. The sky is black, and the street is lit by warm street lamps, illuminated shop windows, "
        "the white headlights and red taillights of the cars, and the glow of traffic lights. Pools of light "
        "alternate with deep shadows between the lamps, and lane markings shine where the headlights hit them. "
        "There is mild low-light camera noise. " + _REALISM),
}


# ---------------------------------------------------------------------------
# 纯函数
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    """按空白切分的词数（官方 seg 的 control_prompt 默认取提示词前 128 个词，也是这样数的）。"""
    return len(text.split())


def target_track_ids(meta: Dict[str, Any]) -> List[int]:
    """场景参与者的 track_id：meta.scenario.entities 里除自车（track_id 0）之外的实体。

    场景模式下每个 .xosc 实体都有 role（cutter / lead / walker …），自车的 track_id 固定为 0（见 DATA_FORMAT.md）。
    随机交通（scenario 为 null）没有"场景参与者"这个概念，选不出窗口，直接报错。
    """
    scenario = meta.get("scenario")
    if not scenario or not scenario.get("entities"):
        raise ValueError("这段数据不是场景模式（meta.scenario 为空），没有场景参与者可以用来选窗口")
    ids = [int(e["track_id"]) for e in scenario["entities"] if int(e["track_id"]) != 0]
    if not ids:
        raise ValueError("场景里除自车外没有其他实体")
    return ids


def target_distances(records: Sequence[Dict[str, Any]], track_ids: Sequence[int],
                     visible_only: bool = False) -> List[float]:
    """每帧场景参与者离自车的最近距离（米，水平距离，即 labels[*].distance）。

    这一帧的 labels 里没有任何一个参与者（超出 max_label_distance_m，或者还没生成）时为 NaN。
    visible_only=True 时只统计实例图里有像素的参与者（labels[*].visible_px > 0）；都不可见的帧也是 NaN。
    """
    wanted = set(int(t) for t in track_ids)
    out = []
    for rec in records:
        ds = [float(o["distance"]) for o in rec.get("labels", []) if o.get("track_id") in wanted
              and (not visible_only or (o.get("visible_px") or 0) > 0)]
        out.append(min(ds) if ds else math.nan)
    return out


def select_window(records: Sequence[Dict[str, Any]], track_ids: Sequence[int],
                  num_frames: int = NUM_FRAMES) -> Dict[str, Any]:
    """按"可见时最近"的规则选窗口，返回窗口信息（写进 job.json 的 window 字段）。

    规则 closest_visible：只在参与者可见的帧里找最近帧；全程不可见时退回 closest_any（所有帧），fallback=True。
    visible_frames_in_window：窗口内参与者可见的帧数，步骤 7 用它判断这段有没有评估价值。
    """
    visible = target_distances(records, track_ids, visible_only=True)
    rule, fallback, distances = "closest_visible", False, visible
    if not np.isfinite(_as_float_array(visible)).any():
        rule, fallback, distances = "closest_any", True, target_distances(records, track_ids)
    start = choose_window(distances, num_frames)       # 帧数不足、全程无目标时在这里报错
    center, center_d = closest_frame(distances)
    in_window = _as_float_array(visible[start:start + num_frames])
    return {"start": int(start), "num_frames": int(num_frames), "center_frame": int(center),
            "center_distance_m": float(center_d), "rule": rule, "fallback": fallback,
            "visible_frames_in_window": int(np.isfinite(in_window).sum()),
            "visible_frames_total": int(np.isfinite(_as_float_array(visible)).sum())}


def _as_float_array(distances_m: Sequence[Optional[float]]) -> np.ndarray:
    return np.array([math.nan if d is None else float(d) for d in distances_m], dtype=float)


def closest_frame(distances_m: Sequence[Optional[float]]) -> Tuple[int, float]:
    """距离最小的帧的下标和距离。NaN / None 表示该帧没有目标，不参与比较；并列时取最早的一帧。"""
    d = _as_float_array(distances_m)
    if d.size == 0 or not np.isfinite(d).any():
        raise ValueError("没有任何一帧有目标距离，无法确定窗口中心")
    d[~np.isfinite(d)] = np.inf
    idx = int(np.argmin(d))          # argmin 遇到并列返回第一个
    return idx, float(d[idx])


def choose_window(distances_m: Sequence[Optional[float]], num_frames: int = NUM_FRAMES) -> int:
    """以最近距离那一帧为中心取 num_frames 帧，返回起始下标（相对于 distances_m 的下标）。

    中心帧放在窗口的第 num_frames // 2 帧（93 帧时前后各 46 帧）；越界时夹到 [0, 总帧数 − num_frames]。
    总帧数不足 num_frames 时报错而不是补帧：补出来的帧没有真值。
    """
    if num_frames < 1:
        raise ValueError(f"num_frames 必须 ≥ 1，得到 {num_frames}")
    total = len(distances_m)
    if total < num_frames:
        raise ValueError(f"数据只有 {total} 帧，不足一个 {num_frames} 帧的窗口（不补帧）")
    center, _ = closest_frame(distances_m)
    start = center - num_frames // 2
    return int(min(max(start, 0), total - num_frames))


def job_name(scene: str, variant: str) -> str:
    return f"{scene}__{variant}"


def spec_name(scene: str, variant: str, combo: str) -> str:
    """spec 的 name 字段。官方用它命名输出文件（<output_dir>/<name>.mp4），批量运行时要求全局唯一。"""
    return f"{scene}__{variant}__{combo}"


def build_spec(name: str, prompt: str, controls_rel: str, combo: str, *, seed: int = DEFAULT_SEED,
               guidance: int = DEFAULT_GUIDANCE) -> Dict[str, Any]:
    """一个官方推理 spec（examples/inference.py -i 的输入）。

    controls_rel：从 spec 文件所在目录到控制视频目录的相对路径（官方以 spec 所在目录解析相对路径）。
    只写官方 InferenceArguments 认识的键；negative_prompt 不写，用官方默认（DEFAULT_NEGATIVE_PROMPT）。
    不写 num_steps / resolution / max_frames，都用官方默认（35 步、"720"、读全部帧）。
    """
    if combo not in COMBOS:
        raise ValueError(f"未知的控制组合：{combo}（可选 {sorted(COMBOS)}）")
    if not 0 <= int(guidance) <= 7:
        raise ValueError(f"guidance 必须是 0–7 的整数，得到 {guidance}")
    spec: Dict[str, Any] = {
        "name": name,
        "prompt": prompt,
        "video_path": f"{controls_rel}/rgb.mp4",
        "guidance": int(guidance),
        "seed": int(seed),
    }
    for key, video in COMBOS[combo].items():
        spec[key] = {"control_path": f"{controls_rel}/{video}.mp4", "control_weight": CONTROL_WEIGHT}
    return spec


def spec_filename(combo: str) -> str:
    return f"spec_{combo}.json"


def output_relpath(combo: str, name: str, model: Optional[str] = None) -> str:
    """生成视频相对任务目录的路径。cloud/run_jobs.py 用同样的规则：-o <任务目录>/outputs/<组合>[__<模型>]，
    官方把结果写成 <output_dir>/<name>.mp4。"""
    sub = combo if not model else f"{combo}__{model.replace('/', '-')}"
    return f"outputs/{sub}/{name}.mp4"


def build_job_record(*, scene: str, variant: str, prompt: str, seed: int, guidance: int, source: Dict[str, Any],
                     window: Dict[str, Any], track_ids: Sequence[int], roles: Sequence[str], fps: float,
                     size_wh: Tuple[int, int],
                     controls_rel: str, combos: Sequence[str]) -> Dict[str, Any]:
    """job.json 的内容：步骤 7 靠它把生成视频的第 k 帧对回数据集的标签。"""
    start, num_frames = window["start"], window["num_frames"]
    data_frames = list(range(start, start + num_frames))
    specs = {}
    for combo in combos:
        name = spec_name(scene, variant, combo)
        specs[combo] = {"file": spec_filename(combo), "name": name,
                        "controls": {k: f"{v}.mp4" for k, v in COMBOS[combo].items()},
                        "expected_output": output_relpath(combo, name)}
    return {
        "job_version": JOB_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scene": scene,
        "variant": variant,
        "prompt": prompt,
        "prompt_words": word_count(prompt),
        "negative_prompt": None,
        "negative_prompt_note": "null = 用官方默认 DEFAULT_NEGATIVE_PROMPT（cosmos_transfer2/config.py）",
        "seed": int(seed),
        "guidance": int(guidance),
        "source": source,
        "window": dict(window, target_track_ids=[int(t) for t in track_ids], target_roles=list(roles),
                       rule_note="closest_visible = 以场景参与者（非自车）在画面中可见（visible_px > 0）时离自车最近的帧"
                                 "为中心；closest_any = 目标全程不可见时的退路，用所有帧（fallback=true）；"
                                 "越界夹到 [0, 总帧数 − num_frames]"),
        "frames": {
            "data_frames": data_frames,
            "note": "生成视频第 k 帧 = 数据帧 data_frames[k] = start + k；标签见 <source.path>/labels/NNNNNN.json",
            "manifest": f"{controls_rel}/manifest.json",
        },
        "video": {"fps": float(fps), "width": int(size_wh[0]), "height": int(size_wh[1]),
                  "fps_note": "写进容器的是数据帧率；官方读入后按同一 fps 写回输出，不重采样",
                  "controls_dir": controls_rel},
        "specs": specs,
    }


# ---------------------------------------------------------------------------
# 文件 I/O
# ---------------------------------------------------------------------------

def scene_records(src: str) -> Tuple[List[Dict[str, Any]], List[int], List[str], Dict[str, Any]]:
    """读一段场景数据（只读 labels，不读图像）：每帧记录、参与者 track_id、role、meta。"""
    from capture.dataset import SequenceReader
    reader = SequenceReader(src)
    if reader.indices != list(range(len(reader.indices))):
        # choose_window 返回的是下标；只有帧号连续且从 0 开始时，下标才等于帧号
        raise ValueError(f"{src} 的帧号不连续（{reader.indices[:3]}…），本函数假设帧号 = 0..N−1")
    ids = target_track_ids(reader.meta)
    roles = [e["role"] for e in reader.meta["scenario"]["entities"] if int(e["track_id"]) in ids]
    records = [reader.load_record(i) for i in reader.indices]
    return records, ids, roles, reader.meta


def scene_window(src: str, num_frames: int = NUM_FRAMES) -> Dict[str, Any]:
    """一个场景的窗口信息（不导出视频）：select_window 的结果加上 target_track_ids、target_roles、frames_total。"""
    records, ids, roles, _ = scene_records(src)
    return dict(select_window(records, ids, num_frames), target_track_ids=ids, target_roles=roles,
                frames_total=len(records))


def ensure_controls(src: str, controls_dir: str, start: int, num_frames: int) -> Dict[str, Any]:
    """导出窗口的控制视频（复用 export_sequence）；已经导出过同一源、同一窗口时直接复用，不重复编码。"""
    from .export import export_sequence, load_manifest
    if os.path.exists(os.path.join(controls_dir, "manifest.json")):
        man = load_manifest(controls_dir)
        same = (man["source"]["path"] == os.path.abspath(src) and man["frames"]["start"] == start
                and man["frames"]["count"] == num_frames and man["frames"]["stride"] == 1
                and all(c in man["controls"] for c in EXPORT_CONTROLS))
        if same:
            return man
    # write_templates=False：控制目录里不放 cosmos_transfer2_5_spec.json 模板，免得和任务目录里的 spec 混淆
    return export_sequence(src, controls_dir, start=start, num_frames=num_frames, stride=1,
                           controls=EXPORT_CONTROLS, write_templates=False)


def build_job(src: str, out_root: str, variant: str, *, prompt: Optional[str] = None, seed: int = DEFAULT_SEED,
              guidance: int = DEFAULT_GUIDANCE, num_frames: int = NUM_FRAMES,
              combos: Sequence[str] = DEFAULT_COMBOS) -> Dict[str, Any]:
    """为一个场景序列生成一个任务目录 <out_root>/<场景>__<变体>/，返回 job.json 的内容。

    prompt 为 None 时用 PROMPTS[variant]。控制视频写到 <out_root>/_controls/<场景>/，同一场景的多个变体共用。
    """
    if prompt is None:
        if variant not in PROMPTS:
            raise ValueError(f"未知的变体：{variant}（内置 {sorted(PROMPTS)}；或者显式传 prompt）")
        prompt = PROMPTS[variant]
    for combo in combos:
        if combo not in COMBOS:
            raise ValueError(f"未知的控制组合：{combo}（可选 {sorted(COMBOS)}）")
    scene = os.path.basename(os.path.normpath(src))
    records, ids, roles, meta = scene_records(src)
    window = select_window(records, ids, num_frames)
    start = window["start"]

    controls_dir = os.path.join(out_root, CONTROLS_DIRNAME, scene)
    man = ensure_controls(src, controls_dir, start, num_frames)
    job_dir = os.path.join(out_root, job_name(scene, variant))
    os.makedirs(job_dir, exist_ok=True)
    controls_rel = os.path.relpath(controls_dir, job_dir).replace(os.sep, "/")   # 例如 ../_controls/cut_in_0000

    for combo in combos:
        spec = build_spec(spec_name(scene, variant, combo), prompt, controls_rel, combo, seed=seed, guidance=guidance)
        with open(os.path.join(job_dir, spec_filename(combo)), "w", encoding="utf-8") as f:
            json.dump(spec, f, ensure_ascii=False, indent=2)

    source = {"scene": scene, "path": os.path.abspath(src), "name": meta.get("name"),
              "frames_total": len(records), "fixed_delta_s": meta.get("fixed_delta_s"),
              "map": meta.get("map"), "weather_config": meta.get("config", {}).get("weather")}
    job = build_job_record(scene=scene, variant=variant, prompt=prompt, seed=seed, guidance=guidance, source=source,
                           window=window,
                           track_ids=ids, roles=roles, fps=man["video"]["fps"],
                           size_wh=(man["video"]["width"], man["video"]["height"]),
                           controls_rel=controls_rel, combos=combos)
    with open(os.path.join(job_dir, "job.json"), "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False, indent=2)
    return job
