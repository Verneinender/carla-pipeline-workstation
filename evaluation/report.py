"""步骤 7d：把 evaluate.py 的结果落盘——CSV、summary.md、按距离的存活率曲线、失败样例拼图。

这里只做 I/O 与画图，不算任何指标（指标全在 evaluate.py / metrics.py）。输出目录的内容：

    per_video.csv              每段视频 × 每个评估类别一行
    groups.csv                 每组（carla；生成视频按 变体/控制组合）× 每个类别一行
    paired.csv                 每段生成视频 × 每个类别，与同场景 carla 原视频的比较
    gt_detail.csv              每个非忽略真值一行（存活与否、配上的检测分数和 IoU）
    summary.md                 上面几张表的 markdown 摘要（脚本也会打印到终端）
    survival_by_distance.png   横轴距离桶、纵轴存活率，每组一条线
    failures/<视频名>.jpg       失败样例：左 CARLA 原视频、右生成视频，同一帧号 k
    failures/carla__<场景>.jpg  CARLA 原视频自己的失败（检测器在原视频上就漏检或多报）

图上的文字一律用英文：cv2.putText 只能画 ASCII，matplotlib 的中文字体也不是每台机器都有。
"""
from __future__ import annotations

import csv
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")   # 无显示器；环境里装的是 matplotlib-base（没有 Qt），也只能用 Agg
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .evaluate import (CARLA_GROUP, CARLA_GROUP_NOTE, ORIGIN_KEPT, ORIGIN_NEW, ORIGIN_PERSISTENT,  # noqa: E402
                       ORIGIN_REMOVED, ROLE_CARLA, ROLE_GENERATED, EvalConfig, FailureFrame, GroupClassResult,
                       OpDet, PairedClassResult, PooledStats, VideoResult, carla_by_scene, select_failures,
                       split_hallucinations)
from .gt import EVAL_CLASSES, GtBox  # noqa: E402

# 失败样例里每个画面缩到这个宽度（像素）。原图 1280×720 → 640×360，两张并排正好 1280 宽。
TILE_W = 640

# 颜色（BGR）
COLOR_GT = (0, 200, 0)            # 真值：绿
COLOR_GT_IGNORED = (150, 150, 150)  # 忽略真值：灰
COLOR_TP = (255, 120, 0)          # 配上真值的检测：蓝（偏亮，暗夜画面上也看得见）
COLOR_FP = (0, 0, 255)            # 幻觉：红（有对照时专指新增幻觉、或原视频上生成后消失的误报）
COLOR_FP_PERSISTENT = (0, 165, 255)  # 原视频就有的误报：橙。不归因于生成，用另一种颜色，免得和新增幻觉混在一起
COLOR_DET_IGNORED = (200, 200, 200)  # 落在忽略真值上的检测：浅灰

# 误报来源在图上的标签（evaluate.ORIGIN_*）：生成画面上 NEW / old，原视频画面上 gone / 不标
ORIGIN_TAGS = {ORIGIN_NEW: "NEW", ORIGIN_PERSISTENT: "old", ORIGIN_REMOVED: "gone", ORIGIN_KEPT: ""}


# ---------------------------------------------------------------------------
# 格式化小工具
# ---------------------------------------------------------------------------

def _num(x: Any, digits: int = 4) -> str:
    """CSV 里的一格：nan 写 "nan"，None 写空串，浮点保留 digits 位小数，字符串原样。"""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    return "nan" if math.isnan(x) else f"{x:.{digits}f}"


def _md(x: float, digits: int = 3) -> str:
    """markdown 里的数：nan 写 "—"（读表的人一眼看出"无定义"而不是 0）。"""
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _signed(x: float, digits: int = 3) -> str:
    return "—" if math.isnan(x) else f"{x:+.{digits}f}"


def bin_label(lo: float, hi: float) -> str:
    """距离桶的名字，例如 "[0,10)"、"[30,inf)"。"""
    def f(v: float) -> str:
        return "inf" if math.isinf(v) else f"{v:g}"
    return f"[{f(lo)},{f(hi)})"


def _frames_str(frames: Sequence[int], limit: Optional[int] = None) -> str:
    """帧号列表 → "2 4 6"；limit 给定时超出部分写成 "… (共 N 帧)"。CSV 里不截断。"""
    frames = list(frames)
    if limit is None or len(frames) <= limit:
        return " ".join(str(k) for k in frames)
    return " ".join(str(k) for k in frames[:limit]) + f" … (共 {len(frames)} 帧)"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def _bin_columns(by_distance: Dict[str, np.ndarray]) -> Dict[str, str]:
    cols = {}
    for lo, hi, n, rate in zip(by_distance["lo"], by_distance["hi"], by_distance["n"], by_distance["rate"]):
        name = bin_label(lo, hi)
        cols[f"n_{name}"] = _num(int(n))
        cols[f"survival_{name}"] = _num(rate)
    return cols


def per_video_rows(results: Sequence[VideoResult]) -> List[Dict[str, str]]:
    rows = []
    for r in sorted(results, key=lambda r: (r.info.role != ROLE_CARLA, r.info.name)):
        for cls in EVAL_CLASSES:
            c = r.classes[cls]
            internal = [n for t in c.tracks for n in t.internal]
            rows.append({
                "video": r.info.name, "role": r.info.role, "scene": r.info.scene,
                "variant": _num(r.info.variant), "combo": _num(r.info.combo), "class": cls,
                "frames": _num(c.num_frames), "num_gt": _num(c.num_gt), "num_ignored": _num(c.num_ignored),
                "num_survived": _num(c.num_survived), "survival_rate": _num(c.survival_rate),
                "num_hallucinated": _num(c.num_hallucinated), "halluc_per_frame": _num(c.halluc_per_frame),
                "AP": _num(c.ap), "AP50": _num(c.ap50), "AP75": _num(c.ap75),
                "num_tracks": _num(len(c.tracks)),
                "dropout_runs": _num(len(internal)),                    # 闪烁段数（两侧都检出、中间丢失）
                "dropout_frames": _num(sum(internal)),                 # 闪烁段的总长
                "max_dropout": _num(max(internal) if internal else 0),
                "leading_missed": _num(sum(t.leading for t in c.tracks)),
                "trailing_missed": _num(sum(t.trailing for t in c.tracks)),
                **_bin_columns(c.by_distance),
            })
    return rows


def _matched_columns(g: GroupClassResult, bins: Sequence[str]) -> Dict[str, str]:
    """groups.csv 里同场景 CARLA 对照的列。CARLA_GROUP 那一行没有对照，全部留空（列必须和别的行一样多）。

    matched_gen_* 是"组内有对照的那部分生成视频"：没有缺失场景时与组本身的数字相同；有缺失场景时
    delta_* 用的是它（不是组的全部视频），所以单独列出来，差值才能从表里复核。
    """
    m = g.matched
    if m is None:
        keys = (["matched_scenes", "missing_scenes", "matched_carla_videos", "matched_carla_num_gt",
                 "matched_carla_survival", "matched_carla_ci_lo", "matched_carla_ci_hi",
                 "matched_carla_halluc_per_frame", "matched_carla_halluc_ci_lo", "matched_carla_halluc_ci_hi",
                 "matched_carla_ap", "matched_carla_ap50", "matched_carla_ap75",
                 "matched_gen_n_videos", "matched_gen_num_gt", "matched_gen_survival",
                 "matched_gen_halluc_per_frame", "matched_gen_ap50",
                 "delta_survival", "delta_halluc_per_frame", "delta_ap50"]
                + list(_split_columns(None, with_frames=False))
                + [f"matched_carla_{p}_{b}" for b in bins for p in ("n", "survival")])
        return {k: "" for k in keys}
    c, s = m.carla, m.generated
    cols = {
        "matched_scenes": " ".join(m.scenes), "missing_scenes": " ".join(m.missing_scenes),
        "matched_carla_videos": " ".join(c.videos), "matched_carla_num_gt": _num(c.num_gt),
        "matched_carla_survival": _num(c.survival_rate),
        "matched_carla_ci_lo": _num(c.survival_ci[0]), "matched_carla_ci_hi": _num(c.survival_ci[1]),
        "matched_carla_halluc_per_frame": _num(c.halluc_per_frame),
        "matched_carla_halluc_ci_lo": _num(c.halluc_ci[0]), "matched_carla_halluc_ci_hi": _num(c.halluc_ci[1]),
        "matched_carla_ap": _num(c.ap), "matched_carla_ap50": _num(c.ap50), "matched_carla_ap75": _num(c.ap75),
        "matched_gen_n_videos": _num(s.n_videos), "matched_gen_num_gt": _num(s.num_gt),
        "matched_gen_survival": _num(s.survival_rate), "matched_gen_halluc_per_frame": _num(s.halluc_per_frame),
        "matched_gen_ap50": _num(s.ap50),
        "delta_survival": _num(m.delta_survival), "delta_halluc_per_frame": _num(m.delta_halluc_per_frame),
        "delta_ap50": _num(m.delta_ap50),
        # 幻觉来源：组内有对照的生成视频各自与原视频逐帧比，再合计（没有对照时帧数为 0，比值为 nan）
        **_split_columns(m.split if m.has_reference else None, with_frames=False),
    }
    cols.update({f"matched_carla_{k}": v for k, v in _bin_columns(c.by_distance).items()})
    return cols


def group_rows(groups: Sequence[GroupClassResult]) -> List[Dict[str, str]]:
    rows = []
    for g in groups:
        s = g.stats
        bins = [bin_label(lo, hi) for lo, hi in zip(s.by_distance["lo"], s.by_distance["hi"])]
        rows.append({
            "group": g.group, "note": CARLA_GROUP_NOTE if g.group == CARLA_GROUP else "",
            "role": g.role, "variant": _num(g.variant), "combo": _num(g.combo),
            "class": g.eval_class, "n_videos": _num(s.n_videos), "n_videos_gt": _num(s.n_videos_gt),
            "frames": _num(s.num_frames), "num_gt": _num(s.num_gt), "num_survived": _num(s.num_survived),
            "survival_rate": _num(s.survival_rate), "survival_ci_lo": _num(s.survival_ci[0]),
            "survival_ci_hi": _num(s.survival_ci[1]),
            "num_hallucinated": _num(s.num_hallucinated), "halluc_per_frame": _num(s.halluc_per_frame),
            "halluc_ci_lo": _num(s.halluc_ci[0]), "halluc_ci_hi": _num(s.halluc_ci[1]),
            "AP": _num(s.ap), "AP50": _num(s.ap50), "AP75": _num(s.ap75),
            "videos": " ".join(s.videos),
            **_bin_columns(s.by_distance),
            **_matched_columns(g, bins),
        })
    return rows


def paired_rows(pairs: Sequence[PairedClassResult]) -> List[Dict[str, str]]:
    return [{
        "video": p.video, "reference": p.reference if p.has_reference else "无对照",
        "scene": p.scene, "variant": _num(p.variant), "combo": _num(p.combo), "class": p.eval_class,
        "num_gt": _num(p.num_gt),
        "survival_carla": _num(p.survival_ref), "survival_gen": _num(p.survival_gen),
        "d_survival": _num(p.d_survival),
        "halluc_pf_carla": _num(p.halluc_pf_ref), "halluc_pf_gen": _num(p.halluc_pf_gen),
        "d_halluc_pf": _num(p.d_halluc_pf),
        "AP50_carla": _num(p.ap50_ref), "AP50_gen": _num(p.ap50_gen), "d_AP50": _num(p.d_ap50),
        "n_lost": _num(len(p.lost_frames)), "lost_frames": _frames_str(p.lost_frames),
        "n_extra_halluc": _num(len(p.extra_halluc_frames)),
        "extra_halluc_frames": _frames_str(p.extra_halluc_frames),
        "n_recovered": _num(len(p.recovered_frames)), "recovered_frames": _frames_str(p.recovered_frames),
        **_split_columns(p.split, with_frames=True),
    } for p in pairs]


def _split_columns(split, with_frames: bool) -> Dict[str, str]:
    """幻觉来源的列（evaluate.HallucSplit）。没有对照（split 为 None）时数值写 nan、帧号留空——
    reference 列已经写明"无对照"，数值列保持可被当成数读（pandas 等读 nan 没问题，读中文会把整列变成字符串）。"""
    nan = float("nan")
    cols = {
        "num_new": _num(split.num_new if split else nan),
        "num_persistent": _num(split.num_persistent if split else nan),
        "num_removed": _num(split.num_removed if split else nan),
        "new_per_frame": _num(split.new_per_frame if split else nan),
        "persistent_per_frame": _num(split.persistent_per_frame if split else nan),
        "removed_per_frame": _num(split.removed_per_frame if split else nan),
        "new_box_h_median_px": _num(split.new_box_h_median_px if split else nan, 1),
    }
    if with_frames:
        cols.update({
            "n_new_frames": _num(len(split.new_frames) if split else nan),
            "new_frames": _frames_str(split.new_frames) if split else "",
            "n_removed_frames": _num(len(split.removed_frames) if split else nan),
            "removed_frames": _frames_str(split.removed_frames) if split else "",
        })
    return cols


def gt_detail_rows(results: Sequence[VideoResult]) -> List[Dict[str, str]]:
    rows = []
    for r in sorted(results, key=lambda r: (r.info.role != ROLE_CARLA, r.info.name)):
        for cls in EVAL_CLASSES:
            for o in r.classes[cls].outcomes:
                rows.append({
                    "video": r.info.name, "role": r.info.role, "scene": r.info.scene,
                    "variant": _num(r.info.variant), "combo": _num(r.info.combo), "class": cls,
                    "k": _num(o.video_frame), "data_frame": _num(o.data_frame), "track_id": _num(o.track_id),
                    "target_role": _num(o.target_role), "category": o.category,
                    "distance_m": _num(o.distance_m, 2), "box_h_px": _num(o.box_h_px, 1),
                    "x1": _num(o.box[0], 1), "y1": _num(o.box[1], 1), "x2": _num(o.box[2], 1), "y2": _num(o.box[3], 1),
                    "survived": _num(o.survived), "det_score": _num(o.det_score), "det_iou": _num(o.det_iou),
                })
    return rows


def write_csv(path: str, rows: Sequence[Dict[str, str]]) -> None:
    """写 CSV；没有行时只写空文件（没有表头可写）。utf-8-sig 让 Excel 打开时中文（"无对照"）不乱码。"""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# summary.md
# ---------------------------------------------------------------------------

def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> List[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


# 主表前的说明：为什么生成组要和"同场景"的 CARLA 对照比，而不是和 CARLA 全部场景比
MATCHED_NOTE = (
    "不同场景的目标距离分布不同（例如 smoke 包里 vehicle 的 [20,30) 米桶全部来自 lead_brake），"
    "拿全部场景的 CARLA 视频和只含部分场景的生成组相比，差异里会混进场景构成的不同。"
    "所以每个生成组只和它所含场景的 CARLA 原视频比（每个场景一段），两边口径相同；Δ = 生成 − 对照。"
    "缺 CARLA 检测结果的场景，其生成视频也不进入本表（两边的场景必须一致），组的全部视频见 groups.csv。")


def _group_has_content(g: GroupClassResult) -> bool:
    """这一行在 markdown 里值不值得列：组本身或它的对照有真值或幻觉。"""
    stats = [g.stats] + ([g.matched.carla] if g.matched is not None else [])
    return any(s.num_gt > 0 or s.num_hallucinated > 0 for s in stats)


def _ci(rate: float, ci: Tuple[float, float]) -> str:
    return f"{_md(rate)} [{_md(ci[0])}, {_md(ci[1])}]"


def _scenes_str(scenes: Sequence[str]) -> str:
    """场景列表：三个以内写全名，多了只写个数（完整列表在 groups.csv）。"""
    if not scenes:
        return "无"
    return " ".join(scenes) if len(scenes) <= 3 else f"{len(scenes)} 个"


def _bin_cells(by_distance: Dict[str, np.ndarray]) -> List[str]:
    return ["—" if n == 0 else f"{rate:.3f} ({n})" for n, rate in zip(by_distance["n"], by_distance["rate"])]


def _matched_row(g: GroupClassResult) -> List[str]:
    m, s = g.matched, g.stats
    missing = _scenes_str(m.missing_scenes)
    if not m.has_reference:
        # 组里的场景全都没有 CARLA 检测结果：对照一侧整列写"无对照"，生成一侧给组本身的数字
        return [g.group, g.eval_class, "无", missing, f"— / {s.num_gt}", "无对照", _ci(s.survival_rate, s.survival_ci),
                "无对照", f"无对照 → {_md(s.halluc_per_frame)}", "无对照", "无对照", f"无对照 → {_md(s.ap50)}",
                "无对照", f"无对照 → {_md(s.ap)}"]
    c, gm = m.carla, m.generated
    return [g.group, g.eval_class, _scenes_str(m.scenes), missing, f"{c.num_gt} / {gm.num_gt}",
            _ci(c.survival_rate, c.survival_ci), _ci(gm.survival_rate, gm.survival_ci), _signed(m.delta_survival),
            f"{_md(c.halluc_per_frame)} → {_md(gm.halluc_per_frame)}",
            _md(m.split.new_per_frame), _md(m.split.removed_per_frame),
            f"{_md(c.ap50)} → {_md(gm.ap50)}", _signed(m.delta_ap50), f"{_md(c.ap)} → {_md(gm.ap)}"]


def _split_note(config: EvalConfig) -> str:
    """主表和配对表前的说明：新增幻觉、消失误报的含义，以及为什么不报 Δ每帧幻觉。"""
    return (f"新增幻觉/帧 = 生成视频的误报中，原视频同一帧同一位置（IoU ≥ {config.ref_iou:g}）没有同类检测"
            f"（分数 ≥ {config.ref_score:g}）的那些，是\"生成凭空加了东西\"的候选；"
            f"消失误报/帧 = 原视频的误报在生成视频同位置找不到同类检测，说明那处场景内容被生成改写了。"
            f"两者分开报而不报 Δ每帧幻觉（在 groups.csv / paired.csv 里）：原视频上检测器本来就有误报，"
            f"生成把那些东西抹掉会让 Δ 变负，看上去像\"生成更好\"，其实是场景内容变了。")


def _stats_table(groups: Iterable[GroupClassResult]) -> List[str]:
    """一组视频自身的统计（不含对照），用于"CARLA 全部场景"和"生成组全部视频"两张参考表。"""
    rows = []
    for g in groups:
        s: PooledStats = g.stats
        rows.append([g.group, g.eval_class, f"{s.n_videos} ({s.n_videos_gt})", str(s.num_gt),
                     _ci(s.survival_rate, s.survival_ci), _ci(s.halluc_per_frame, s.halluc_ci),
                     _md(s.ap), _md(s.ap50), _md(s.ap75)])
    return _table(["组", "类别", "视频（有真值）", "真值", "存活率 [95% CI]", "每帧幻觉 [95% CI]",
                   "AP", "AP50", "AP75"], rows)


def summary_markdown(results: Sequence[VideoResult], groups: Sequence[GroupClassResult],
                     pairs: Sequence[PairedClassResult], config: EvalConfig,
                     context: Optional[Dict[str, str]] = None,
                     failures: Optional[Dict[str, List[FailureFrame]]] = None) -> str:
    """几张表的 markdown 摘要。context 是"输入从哪来"的几行说明（键 → 值），原样列在开头。

    "既没有真值、也没有幻觉"的行（例如 cut_in 视频的 person 类）在 markdown 里省略，免得淹没有内容的行；
    CSV 里保留全部行。
    """
    n_carla = sum(r.info.role == ROLE_CARLA for r in results)
    n_gen = sum(r.info.role == ROLE_GENERATED for r in results)
    bins = [bin_label(lo, hi) for lo, hi in zip(config.bins_m[:-1], config.bins_m[1:])]
    lines = ["# 标签一致性评估（步骤 7）", ""]
    for key, value in (context or {}).items():
        lines.append(f"- {key}：{value}")
    lines += [
        f"- 视频：carla {n_carla} 段、generated {n_gen} 段",
        f"- 工作点：分数 ≥ {config.score_thr:g}、IoU ≥ {config.iou_thr:g}；距离桶（米）{' '.join(bins)}",
        "- 存活率 = Σ存活/Σ真值；置信区间按视频 bootstrap（95%），只有 1 段有真值的视频时区间退化为点",
        "- AP 把各帧合并后重新计算（不是各视频 AP 的平均）；— 表示无定义（没有真值）",
        "- 既无真值也无幻觉的行省略（CSV 里有全部行）",
        "",
        "## 生成组 vs 同场景 CARLA 对照",
        "",
        MATCHED_NOTE,
        "",
        _split_note(config),
        "",
    ]
    gen_groups = [g for g in groups if g.matched is not None]
    lines += _table(
        ["组", "类别", "对照场景", "缺对照场景", "真值 对照/生成", "存活率 对照 [95% CI]", "存活率 生成 [95% CI]",
         "Δ存活率", "每帧幻觉 对照 → 生成", "新增幻觉/帧", "消失误报/帧", "AP50 对照 → 生成", "ΔAP50",
         "AP 对照 → 生成"],
        (_matched_row(g) for g in gen_groups if _group_has_content(g)))

    if any(g.matched.missing_scenes for g in gen_groups):
        lines += ["", "### 生成组的全部视频（含缺对照的场景，不能与上表的对照直接比）", ""]
        lines += _stats_table(g for g in gen_groups if _group_has_content(g))

    carla_rows = [g for g in groups if g.group == CARLA_GROUP and _group_has_content(g)]
    if carla_rows:
        lines += ["", f"### 参考：CARLA 原视频（{CARLA_GROUP_NOTE}）", ""]
        lines += _stats_table(carla_rows)

    lines += ["", "## 按距离的存活率（生成组 vs 同场景 CARLA 对照）", "",
              "格子里是 存活率 (真值数)；每组两行，口径同上表。", ""]
    dist_rows = []
    for g in gen_groups:
        m = g.matched
        if m.has_reference:
            if m.carla.num_gt == 0 and m.generated.num_gt == 0:
                continue
            dist_rows.append([g.group, g.eval_class, f"对照（{m.carla.n_videos_gt} 段）"]
                             + _bin_cells(m.carla.by_distance))
            dist_rows.append([g.group, g.eval_class, f"生成（{m.generated.n_videos_gt} 段）"]
                             + _bin_cells(m.generated.by_distance))
        elif g.stats.num_gt > 0:
            dist_rows.append([g.group, g.eval_class, f"生成（{g.stats.n_videos_gt} 段，无对照）"]
                             + _bin_cells(g.stats.by_distance))
    lines += _table(["组", "类别", "一侧"] + bins, dist_rows)

    lines += ["", "## 配对比较（生成视频 − 同场景 CARLA 原视频）", "",
              "丢失帧 = 原视频检出、生成后丢失；恢复帧 = 原视频漏检、生成后检出（反方向）；"
              "新增 / 原有 / 消失 = 每帧新增幻觉、原视频就有的误报、原视频误报消失的个数（定义见上一节）；"
              "新增框高 = 新增幻觉框高的中位数（像素）。完整帧号见 paired.csv。", ""]
    shown_pairs = [p for p in pairs
                   if p.num_gt > 0 or (p.halluc_pf_gen or 0) > 0 or (p.has_reference and p.halluc_pf_ref > 0)]
    lines += _table(
        ["生成视频", "类别", "真值", "存活率 carla → 生成", "Δ存活率", "ΔAP50",
         "新增 / 原有 / 消失（每帧）", "新增框高 px", "丢失帧", "新增幻觉帧", "恢复帧"],
        ([p.video, p.eval_class, str(p.num_gt)] + (
            [f"{_md(p.survival_ref)} → {_md(p.survival_gen)}", _signed(p.d_survival), _signed(p.d_ap50),
             f"{_md(p.split.new_per_frame)} / {_md(p.split.persistent_per_frame)} / "
             f"{_md(p.split.removed_per_frame)}",
             _md(p.split.new_box_h_median_px, 0),
             _frames_str(p.lost_frames, 12) or "无",
             _frames_str(p.split.new_frames, 12) or "无", _frames_str(p.recovered_frames, 12) or "无"]
            if p.has_reference else
            [f"无对照 → {_md(p.survival_gen)}", "无对照", "无对照", "无对照", "无对照", "—", "无对照", "—"])
         for p in shown_pairs))

    lines += ["", "## 每段视频", "",
              "闪烁 = 前后帧都检出、中间丢失的段：段数 / 总帧数 / 最长；开头、结尾未检出不算闪烁。", ""]
    rows = []
    for r in sorted(results, key=lambda r: (r.info.role != ROLE_CARLA, r.info.name)):
        for cls in EVAL_CLASSES:
            c = r.classes[cls]
            if c.num_gt == 0 and c.num_hallucinated == 0:
                continue
            internal = [n for t in c.tracks for n in t.internal]
            rows.append([r.info.name, cls, str(c.num_gt), str(c.num_survived), _md(c.survival_rate),
                         str(c.num_hallucinated), _md(c.halluc_per_frame), _md(c.ap), _md(c.ap50),
                         f"{len(internal)} / {sum(internal)} / {max(internal) if internal else 0}",
                         f"{sum(t.leading for t in c.tracks)} / {sum(t.trailing for t in c.tracks)}"])
    lines += _table(["视频", "类别", "真值", "存活", "存活率", "幻觉", "每帧幻觉", "AP", "AP50",
                     "闪烁 段/帧/最长", "开头/结尾未检出"], rows)

    if failures is not None:
        lines += ["", "## 失败样例", ""]
        if not failures:
            lines.append("没有失败帧（或找不到视频文件），没有生成拼图。")
        for name, frames in failures.items():
            lines.append(f"- failures/{name}.jpg：帧 " + ", ".join(f"{f.video_frame}（{f.kind}）" for f in frames))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 存活率 × 距离 曲线
# ---------------------------------------------------------------------------

def plot_survival_by_distance(groups: Sequence[GroupClassResult], path: str, config: EvalConfig) -> None:
    """每个评估类别一个子图；横轴距离桶（类别轴，等间距），纵轴存活率，点旁标真值数 n。

    每个生成组一种颜色：实线 = 生成视频，同色虚线 = 它的同场景 CARLA 对照（口径见 evaluate.MatchedReference），
    两条线的差就是这一组的 Δ。不画"CARLA 全部场景"：它和生成组的场景构成不同，放在一起会诱导读图的人直接比。
    组里有缺对照的场景时，实线只含有对照的那部分视频（与虚线同一批场景），图例里标 "matched scenes"；
    组里全都没有对照时只画实线（组的全部视频），图例标 "no CARLA reference"。
    各组、各线在横向错开一点，否则重合的点（例如都是 1.0）和 n 标注会互相盖住；空桶（n = 0）不画点。
    图例放在图下方、两个子图共用：同一组在两个子图里颜色相同。
    """
    bins = [bin_label(lo, hi) for lo, hi in zip(config.bins_m[:-1], config.bins_m[1:])]
    x = np.arange(len(bins), dtype=float)
    gen_groups = [g for g in groups if g.matched is not None]
    colors = {label: plt.cm.tab10(i % 10) for i, label in enumerate(dict.fromkeys(g.group for g in gen_groups))}

    def n_videos(k: int) -> str:
        return f"{k} video" + ("s" if k != 1 else "")

    fig, axes = plt.subplots(1, len(EVAL_CLASSES), figsize=(6 * len(EVAL_CLASSES), 4.5), squeeze=False)
    legend: Dict[str, Any] = {}
    for ax, cls in zip(axes[0], EVAL_CLASSES):
        lines = []   # (stats, style, 标注方向, 组序号)
        for j, g in enumerate(g for g in gen_groups if g.eval_class == cls):
            m, color = g.matched, colors[g.group]
            if m.has_reference:
                if m.generated.num_gt == 0 and m.carla.num_gt == 0:
                    continue
                tag = " [matched scenes]" if m.missing_scenes else ""
                lines.append((m.generated, dict(color=color, linestyle="-", linewidth=1.8, marker="o", markersize=5,
                                                label=f"{g.group}: generated{tag} ({n_videos(m.generated.n_videos)})"),
                              +1, j))
                lines.append((m.carla, dict(color=color, linestyle="--", linewidth=1.5, marker="s", markersize=6,
                                            markerfacecolor="none",
                                            label=f"{g.group}: CARLA, same scenes ({n_videos(m.carla.n_videos)})"),
                              -1, j))
            elif g.stats.num_gt > 0:
                lines.append((g.stats, dict(color=color, linestyle="-", linewidth=1.8, marker="o", markersize=5,
                                            label=f"{g.group}: generated, no CARLA reference "
                                                  f"({n_videos(g.stats.n_videos)})"), +1, j))
        for i, (stats, style, side, j) in enumerate(lines):
            dx = (i - (len(lines) - 1) / 2) * 0.04
            n, rate = stats.by_distance["n"], stats.by_distance["rate"]
            ok = n > 0
            (handle,) = ax.plot(x[ok] + dx, rate[ok], **style)
            legend.setdefault(style["label"], handle)
            # n 的标注：生成在点上方、对照在点下方，并按组上下错开 3 档——各组 n 常常相同、点又挨得很近
            offset = side * (5 + 9 * (j % 3)) - (6 if side < 0 else 0)
            for xi, yi, ni in zip(x[ok] + dx, rate[ok], n[ok]):
                ax.annotate(f"n={ni}", (xi, yi), textcoords="offset points", xytext=(3, offset),
                            fontsize=7, color=style["color"])
        ax.set_xticks(x)
        ax.set_xticklabels(bins)
        ax.set_xlim(-0.5, len(bins) - 0.5)
        ax.set_ylim(-0.08, 1.15)
        ax.set_xlabel("distance to ego (m)")
        ax.set_ylabel("survival rate")
        ax.set_title(f"{cls}")
        ax.grid(alpha=0.3)
        if not lines:
            ax.text(0.5, 0.5, "no ground truth", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle(f"Survival rate by distance (score >= {config.score_thr:g}, IoU >= {config.iou_thr:g}); "
                 f"solid = generated, dashed = CARLA original of the same scenes")
    legend_rows = math.ceil(len(legend) / 2)
    fig.set_size_inches(6 * len(EVAL_CLASSES), 4.5 + 0.22 * legend_rows)
    if legend:
        # matplotlib 的多列图例按列填充：先列全部生成（实线）、再列全部对照（虚线），
        # 每一行就是"某组生成 | 同组对照"并排（组都有对照时严格对齐）
        order = sorted(legend, key=lambda label: "CARLA, same scenes" in label)
        fig.legend([legend[k] for k in order], order, loc="lower center", ncol=2, fontsize=8, frameon=False)
    bottom = (0.22 * legend_rows + 0.1) / (4.5 + 0.22 * legend_rows)
    fig.tight_layout(rect=(0, bottom, 1, 0.95))
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 失败样例拼图
# ---------------------------------------------------------------------------

def read_video_frames(path: str, frames: Iterable[int]) -> Dict[int, np.ndarray]:
    """用 cv2 顺序解码，只留 frames 里的帧（BGR uint8）。读到最大帧号就停。

    顺序 grab()、需要时才 retrieve()：grab 只解码不转换颜色，比逐帧 read() 省；不用 CAP_PROP_POS_FRAMES 跳帧，
    因为 H.264 按帧号定位在不少 OpenCV/ffmpeg 组合上不精确（会落到附近的关键帧），帧号错一帧框就对不上画面。
    视频比期望短时，缺的帧不在返回值里，由调用方处理。
    """
    wanted = set(int(k) for k in frames)
    out: Dict[int, np.ndarray] = {}
    if not wanted:
        return out
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cv2 打不开视频 {path}")
    try:
        last = max(wanted)
        for k in range(last + 1):
            if not cap.grab():
                break
            if k in wanted:
                ok, img = cap.retrieve()
                if ok:
                    out[k] = img
    finally:
        cap.release()
    return out


def scaled_rect(box: Sequence[float], scale: float) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """连续像素坐标的框 [x1, y1, x2, y2] → 缩放后 cv2.rectangle 要的两个角点（含端点的像素下标）。

    连续坐标里 [x1, x2) 覆盖的是第 x1 … x2−1 列像素（x2 是右边界，见 metrics.py 的框约定）；
    缩放 scale 倍后覆盖 round(x1·s) … round(x2·s)−1 列。cv2.rectangle 的两个角点都是"画在上面"的像素，
    所以右下角要减 1，否则框会向右下多出一个像素。
    """
    x1, y1, x2, y2 = (float(v) * scale for v in box)
    p1 = (int(round(x1)), int(round(y1)))
    p2 = (max(int(round(x2)) - 1, p1[0]), max(int(round(y2)) - 1, p1[1]))
    return p1, p2


def _text(img: np.ndarray, text: str, org: Tuple[int, int], color, scale: float = 0.45) -> None:
    """黑边彩字，在任何背景上都看得清。org 是文字左下角；超出画面时往里挪。"""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = int(min(max(org[0], 0), img.shape[1] - w - 1))
    y = int(min(max(org[1], h + 1), img.shape[0] - base - 1))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_panel(frame_bgr: Optional[np.ndarray], gts: Sequence[GtBox], dets: Sequence[OpDet],
               width: int, height: int, label: str, tile_w: int = TILE_W,
               fp_origins: Optional[Dict[OpDet, str]] = None) -> np.ndarray:
    """一个画面：缩放到 tile_w 宽，画真值框和工作点上的检测框。frame_bgr 为 None 时画灰底（视频缺失）。

    真值框粗（4 像素）、检测框细（2 像素）且后画：两者完全重合时（oracle），细的检测框压在粗的真值框中间，
    两种颜色都还能看见。真值标签写在框的左上方外侧，检测分数写在框的左下方外侧，互不遮挡。
    fp_origins：误报 → 来源（evaluate.split_hallucinations 的结果）。给了就在分数后面标 NEW / old / gone，
    并把"原视频就有"的误报画成橙色——图上的红框只剩值得看的那些（新增幻觉、生成后消失的原视频误报）。
    """
    scale = tile_w / float(width)
    tile_h = int(round(height * scale))
    if frame_bgr is None:
        tile = np.full((tile_h, tile_w, 3), 64, dtype=np.uint8)
        _text(tile, "video not found", (tile_w // 2 - 70, tile_h // 2), (255, 255, 255), 0.6)
    else:
        if frame_bgr.shape[:2] != (height, width):
            raise ValueError(f"视频帧是 {frame_bgr.shape[1]}×{frame_bgr.shape[0]}，期望 {width}×{height}")
        tile = np.ascontiguousarray(cv2.resize(frame_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA))
    for g in gts:
        color = COLOR_GT_IGNORED if g.ignore else COLOR_GT
        p1, p2 = scaled_rect(g.box, scale)
        cv2.rectangle(tile, p1, p2, color, 4)
        _text(tile, f"t{g.track_id} {g.distance_m:.1f}m" + (" ign" if g.ignore else ""), (p1[0], p1[1] - 6), color)
    for d in dets:
        origin = (fp_origins or {}).get(d)
        color = {"TP": COLOR_TP, "FP": COLOR_FP}.get(d.status, COLOR_DET_IGNORED)
        if origin in (ORIGIN_PERSISTENT, ORIGIN_KEPT):
            color = COLOR_FP_PERSISTENT
        tag = ORIGIN_TAGS.get(origin, "")
        p1, p2 = scaled_rect(d.box, scale)
        cv2.rectangle(tile, p1, p2, color, 2)
        _text(tile, f"{d.eval_class[0]} {d.score:.2f}" + (f" {tag}" if tag else ""), (p1[0], p2[1] + 16), color)
    _text(tile, label, (8, 20), (255, 255, 255), 0.55)
    return tile


def _title_bar(width: int, text: str, scale: float = 0.5) -> np.ndarray:
    """黑底白字的标题条；文字太长时按词换行。"""
    words, lines, cur = text.split(" "), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cv2.getTextSize(trial, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width - 16 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    lines.append(cur)
    bar = np.zeros((10 + 20 * len(lines), width, 3), dtype=np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(bar, line, (8, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def _stack_rows(rows: Sequence[np.ndarray]) -> np.ndarray:
    """不同高度的行竖着拼；宽度不同时右侧补黑。"""
    w = max(r.shape[1] for r in rows)
    padded = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows]
    return np.vstack(padded)


def _grid(tiles: Sequence[np.ndarray], cols: int) -> np.ndarray:
    rows = []
    for i in range(0, len(tiles), cols):
        chunk = list(tiles[i:i + cols])
        h = max(t.shape[0] for t in chunk)
        chunk = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in chunk]
        while len(chunk) < cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows.append(np.hstack(chunk))
    return _stack_rows(rows)


def _frame_dets(result: Optional[VideoResult], k: int) -> List[OpDet]:
    if result is None:
        return []
    return [d for cls in EVAL_CLASSES for d in result.classes[cls].op_dets if d.video_frame == k]


def _data_frame(result: VideoResult, k: int) -> str:
    if result.info.data_frames:
        return str(result.info.data_frames[k])
    return str(result.gt_frames[k][0].data_frame) if result.gt_frames[k] else "?"


def _title(result: VideoResult, f: FailureFrame, max_reasons: int = 3) -> str:
    reasons = list(f.reasons[:max_reasons]) + ([f"(+{len(f.reasons) - max_reasons} more)"]
                                               if len(f.reasons) > max_reasons else [])
    return f"k={f.video_frame} data_frame={_data_frame(result, f.video_frame)} [{f.kind}] " + "; ".join(reasons)


def failure_mosaic_generated(gen: VideoResult, ref: Optional[VideoResult], failures: Sequence[FailureFrame],
                             gen_frames: Dict[int, np.ndarray], ref_frames: Dict[int, np.ndarray],
                             width: int, height: int) -> np.ndarray:
    """生成视频的失败拼图：每个失败帧一行，左 CARLA 原视频、右生成视频，同一帧号 k，上面一条标题。

    左边的检测来自原视频自己的检测结果（ref），真值两边相同；ref 为 None（没有原视频的检测文件）时
    左边只画真值。读不到的帧画灰底。有 ref 时误报按来源上色：右边新增幻觉红色标 NEW、原视频就有的橙色标 old；
    左边生成后消失的误报红色标 gone、仍在的橙色。
    """
    gen_origins: Dict[OpDet, str] = {}
    ref_origins: Dict[OpDet, str] = {}
    if ref is not None:
        for cls in EVAL_CLASSES:
            _, gen_fps, ref_fps = split_hallucinations(gen, ref, cls)
            gen_origins.update({f.det: f.origin for f in gen_fps})
            ref_origins.update({f.det: f.origin for f in ref_fps})
    rows = []
    for f in failures:
        k = f.video_frame
        left = draw_panel(ref_frames.get(k), gen.gt_frames[k], _frame_dets(ref, k), width, height,
                          "CARLA original" + ("" if ref is not None else " (no detections)"),
                          fp_origins=ref_origins)
        right = draw_panel(gen_frames.get(k), gen.gt_frames[k], _frame_dets(gen, k), width, height,
                           f"generated {gen.info.variant}/{gen.info.combo}", fp_origins=gen_origins)
        pair = np.hstack([left, right])
        rows.append(np.vstack([_title_bar(pair.shape[1], _title(gen, f)), pair]))
    return _stack_rows(rows)


def failure_mosaic_single(result: VideoResult, failures: Sequence[FailureFrame], frames: Dict[int, np.ndarray],
                          width: int, height: int, cols: int = 2) -> np.ndarray:
    """单段视频（CARLA 原视频）自己的失败拼图：每帧一格（标题 + 画面），cols 列。"""
    tiles = []
    for f in failures:
        k = f.video_frame
        panel = draw_panel(frames.get(k), result.gt_frames[k], _frame_dets(result, k), width, height,
                           result.info.name)
        tiles.append(np.vstack([_title_bar(panel.shape[1], _title(result, f)), panel]))
    return _grid(tiles, cols)


def write_failures(out_dir: str, results: Sequence[VideoResult], videos_dir: Optional[str], max_frames: int,
                   sizes: Dict[str, Tuple[int, int]], log=print) -> Dict[str, List[FailureFrame]]:
    """为每段生成视频和每段 carla 视频挑失败帧、读帧、拼图，写到 out_dir/failures/。

    sizes：视频名 → (宽, 高)，来自检测文件头（已与 job 核对过）。找不到视频文件时跳过这段视频的拼图、
    打一行提示，不中断整个评估。返回 视频名 → 画进图里的失败帧（没有失败帧的视频不在里面）。
    """
    written: Dict[str, List[FailureFrame]] = {}
    if max_frames <= 0:
        return written
    fail_dir = os.path.join(out_dir, "failures")
    refs = carla_by_scene(results)

    def video_path(r: Optional[VideoResult]) -> Optional[str]:
        if r is None or videos_dir is None or not r.info.video_file:
            return None
        p = os.path.join(videos_dir, r.info.video_file)
        return p if os.path.isfile(p) else None

    def carla_video_path(scene: str) -> Optional[str]:
        # 没有原视频的检测文件时，仍按命名约定 carla__<场景>.mp4 去找原视频画面，至少能看到真值框落在哪里
        ref = refs.get(scene)
        if ref is not None:
            return video_path(ref)
        if videos_dir is None:
            return None
        p = os.path.join(videos_dir, f"carla__{scene}.mp4")
        return p if os.path.isfile(p) else None

    for r in sorted(results, key=lambda r: (r.info.role != ROLE_CARLA, r.info.name)):
        is_gen = r.info.role == ROLE_GENERATED
        ref = refs.get(r.info.scene) if is_gen else None
        failures = select_failures(r, ref, max_frames)
        if not failures:
            continue
        path = video_path(r)
        if path is None:
            log(f"  跳过失败样例 {r.info.name}：在 {videos_dir} 里找不到视频 {r.info.video_file}")
            continue
        ks = [f.video_frame for f in failures]
        width, height = sizes[r.info.name]
        frames = read_video_frames(path, ks)
        if len(frames) < len(ks):
            log(f"  注意：{os.path.basename(path)} 读不到帧 {sorted(set(ks) - set(frames))}，画成灰底")
        if is_gen:
            ref_path = carla_video_path(r.info.scene)
            ref_frames = read_video_frames(ref_path, ks) if ref_path else {}
            if ref_path is None:
                log(f"  注意：{r.info.name} 找不到同场景的 CARLA 原视频，左边画成灰底")
            mosaic = failure_mosaic_generated(r, ref, failures, frames, ref_frames, width, height)
        else:
            mosaic = failure_mosaic_single(r, failures, frames, width, height)
        os.makedirs(fail_dir, exist_ok=True)
        out_path = os.path.join(fail_dir, f"{r.info.name}.jpg")
        cv2.imwrite(out_path, mosaic, [cv2.IMWRITE_JPEG_QUALITY, 90])
        written[r.info.name] = failures
    return written


# ---------------------------------------------------------------------------
# 一次写全部
# ---------------------------------------------------------------------------

def write_report(out_dir: str, results: Sequence[VideoResult], groups: Sequence[GroupClassResult],
                 pairs: Sequence[PairedClassResult], config: EvalConfig, *, videos_dir: Optional[str],
                 max_failures: int, sizes: Dict[str, Tuple[int, int]],
                 context: Optional[Dict[str, str]] = None, log=print) -> str:
    """写出模块说明里列的全部文件，返回 summary.md 的内容。"""
    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "per_video.csv"), per_video_rows(results))
    write_csv(os.path.join(out_dir, "groups.csv"), group_rows(groups))
    write_csv(os.path.join(out_dir, "paired.csv"), paired_rows(pairs))
    write_csv(os.path.join(out_dir, "gt_detail.csv"), gt_detail_rows(results))
    plot_survival_by_distance(groups, os.path.join(out_dir, "survival_by_distance.png"), config)
    failures = write_failures(out_dir, results, videos_dir, max_failures, sizes, log=log)
    summary = summary_markdown(results, groups, pairs, config, context,
                               failures if max_failures > 0 else None)
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary)
    return summary
