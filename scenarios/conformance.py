"""一致性检查：场景文件里写的参数，与仿真里实际发生的是否一致。

纯计算（NumPy + 标准库），不 import carla。输入是采集数据的逐帧记录（docs/DATA_FORMAT.md 的
labels/NNNNNN.json，格式版本 2 起带场景字段），输出"设定值 / 实测值 / 偏差"表。

一、为什么要做
    .xosc 里写"前车以 4 m/s² 减速"，并不保证仿真里前车真的以 4 m/s² 减速：执行器（ScenarioRunner）
    有自己的解释（例如把 SpeedAction 的 value 当成持续时间），控制器有自己的动态（simple_vehicle_control
    实测平均 4.1–4.3 m/s²），变道的实际路程与写进文件的名义值不成比例。数据集的标签如果写
    "前车减速度 4"，就应该先量一量。做法：从采集到的位姿里量出实际值，与设定值并排列出来。

二、量的时候用什么
    * 位置：自车用 record["ego_world"] 的平移部分；目标用 box3d.center（右手自车坐标）经 ego_world
      变回世界坐标。所有世界坐标先转成右手系（y 取反），这样"左侧为正"的叉积符号是常规的。
    * 速度：用位置对时间求导（np.gradient，中心差分），不用 labels 里报告的 speed，也不用仿真器的速度：
      我们要检查的是"实际怎么动的"，位置是最直接的观测。中心差分还能抹掉 simple_vehicle_control
      逐帧 8.21/8.44 m/s 交替的锯齿。
    * 减速度：对制动阶段的速度做最小二乘直线拟合，取斜率。为什么不用"首尾两点速度差 ÷ 时间"：
      (1) 两点法只用两个样本，任何一帧的噪声都直接进结果；(2) 制动的开头和结尾有过渡段
      （控制器响应、最后低速蠕动），首尾点恰好落在过渡段里，"首尾"取在哪里会让结果差很多。
      这里只拟合速度在 [v_end + 10%Δv, v_start − 10%Δv] 之间的样本（类似上升时间的 10%–90% 定义），
      避开两端过渡段，用中间所有样本平均掉噪声。拟合直线与巡航速度的交点就是"制动开始时刻"，
      精度可以优于一帧。
    * 场景时间：DATA_FORMAT 规定场景时间 = time_s + fixed_delta_s（第 0 帧已经是场景的第一个步长）。

三、距离（与 scenarios/logical.py 第五节的定义一致）
    * 纵向位置/间距：**沿自车实际轨迹的弧长**。把目标中心投影到自车走过的折线上（垂足），
      读出垂足的弧长坐标，减去自车当时的弧长坐标。自车全程在本车道中心行驶，它的轨迹就是
      "自车车道中心线"，这与生成器"沿自车车道中心线的弧长"是同一个量。不用直线距离，也不用自车
      坐标的 x：道路 10 弧段上，前方 45 m 处的行人在自车坐标里 x 只有 36 m。
      目标超出自车走过的范围时（例如前车停在自车停车点之前），沿折线最后一段的方向延长；
      延长部分按直线算，弯道上会略有误差。
    * 横向位置：到自车轨迹的有符号距离，左正。
    * "中心距"：两个 3D 框中心的水平直线距离，即 labels 里的 distance，与 SR 的 cartesianDistance 同义，
      用来核对触发距离类参数。
    * "近似净距"：纵向弧长间距的绝对值减去两车半长之和，只在横向有重叠的帧上算。自车不在 labels 里，
      它的尺寸用参数 ego_size_m（默认林肯 MKZ 2020 的 4.89 × 2.09 m）；目标尺寸用 box3d.size。
    * "疑似碰撞"：在自车坐标系里把两个框都当成与自车轴对齐的矩形，有重叠就算。

四、"不适用"
    有的量在某个样本上量不出有意义的值：场景在切入车减到最终速度之前就结束了、制动根本没发生、
    事件发生在开场 1 s 之内（这时"相对偏差"的分母接近 0，0.4 s 对 0.15 s 就是 −62%，没有意义）。
    这些行标为"不适用"并写明原因，不给出误导性的相对偏差；能比较的仍给出绝对偏差。
"""
from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 林肯 MKZ 2020（vehicle.lincoln.mkz_2020）的长、宽（米），CARLA bounding_box.extent × 2 的近似
DEFAULT_EGO_SIZE_M = (4.89, 2.09)
# 事件时刻早于这个值（秒）时不算相对偏差，只给绝对偏差
MIN_TIME_FOR_REL_DEV_S = 1.0
# 位置类设定值的绝对值小于这个值（米）时同理（例如切入车初始领先量 −0.11 m，误差 0.2 m 就是 −178%）
MIN_DISTANCE_FOR_REL_DEV_M = 2.0


# --------------------------------------------------------------------------
# 结果表
# --------------------------------------------------------------------------
@dataclass
class Row:
    """一行"设定值 / 实测值"。

    source：设定值从哪来。"param" = 场景参数；"predicted" = logical.py 的运动学预测
            （例如"自车何时开始制动"不是参数，而是参数推出来的）；"nominal" = 写进 xosc 的名义值，
            已知 SR 的实现与它不成稳定关系（偏差属于 SR 实现偏差，不是场景错了）；"" = 只有实测值。
    na_reason：非空时这一行"不适用"：不给相对偏差，表格里显示原因。
    rel_ok：False 时只给绝对偏差（例如开场 1 s 内的事件时刻）。
    """
    quantity: str
    unit: str
    set_value: Optional[float]
    measured: Optional[float]
    source: str = "param"
    note: str = ""
    na_reason: str = ""
    rel_ok: bool = True

    @property
    def applicable(self) -> bool:
        return not self.na_reason

    @property
    def abs_dev(self) -> Optional[float]:
        """绝对偏差：实测 − 设定（单位同 unit）。"""
        if not self.applicable or self.set_value is None or self.measured is None:
            return None
        if isinstance(self.set_value, (bool, np.bool_)) or isinstance(self.measured, (bool, np.bool_)):
            return None
        return float(self.measured - self.set_value)

    @property
    def rel_dev(self) -> Optional[float]:
        """相对偏差 (实测 − 设定) / |设定|；不适用、任一侧缺失、设定值为 0 或 rel_ok=False 时为 None。"""
        dev = self.abs_dev
        if dev is None or not self.rel_ok or abs(self.set_value) < 1e-12:
            return None
        return dev / abs(self.set_value)

    def to_dict(self) -> dict:
        return {"quantity": self.quantity, "unit": self.unit, "set": self.set_value,
                "measured": self.measured, "abs_dev": self.abs_dev, "rel_dev": self.rel_dev,
                "source": self.source, "applicable": self.applicable, "na_reason": self.na_reason,
                "note": self.note}


def _disp_width(text: str) -> int:
    """终端显示宽度：中文等全角字符占两格。对齐表格要用它，不能用 len。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int, right: bool = False) -> str:
    gap = " " * max(width - _disp_width(text), 0)
    return gap + text if right else text + gap


def _fmt_value(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "是" if v else "否"
    return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"


_SOURCE_NAMES = {"param": "参数", "predicted": "预测", "nominal": "名义", "": ""}


def format_table(rows: Sequence[Row]) -> str:
    """把结果打印成对齐的文本表格。"""
    header = ["量", "单位", "设定值", "来源", "实测值", "绝对偏差", "相对偏差", "说明"]
    body = []
    for r in rows:
        if not r.applicable:
            abs_text, rel_text, note = "不适用", "不适用", f"不适用：{r.na_reason}" + (f"；{r.note}" if r.note else "")
        else:
            a, d = r.abs_dev, r.rel_dev
            abs_text = "—" if a is None else f"{a:+.3f}"
            rel_text = "—" if d is None else f"{d * 100:+.1f}%"
            note = r.note
        body.append([r.quantity, r.unit, _fmt_value(r.set_value), _SOURCE_NAMES.get(r.source, r.source),
                     _fmt_value(r.measured), abs_text, rel_text, note])
    widths = [max(_disp_width(row[i]) for row in [header] + body) for i in range(len(header))]
    numeric = {2, 4, 5, 6}
    lines = ["  ".join(_pad(h, widths[i], i in numeric) for i, h in enumerate(header)).rstrip(),
             "  ".join("-" * w for w in widths)]
    for row in body:
        lines.append("  ".join(_pad(c, widths[i], i in numeric) for i, c in enumerate(row)).rstrip())
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 读数据、提取轨迹
# --------------------------------------------------------------------------
def load_sequence(seq_dir) -> Tuple[dict, List[dict]]:
    """读一段采集的 meta.json 和全部 labels/*.json（按帧号排序）。只读 JSON，不读图像。"""
    seq_dir = Path(seq_dir)
    meta = json.loads((seq_dir / "meta.json").read_text(encoding="utf-8"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((seq_dir / "labels").glob("*.json"))]
    return meta, records


@dataclass
class RoleTrack:
    """一个场景实体的逐帧轨迹。不在某帧 labels 里时对应位置为 NaN。"""
    role: str
    xy_world: np.ndarray      # N×2，右手世界坐标（米）
    center_ego: np.ndarray    # N×3，右手自车坐标（米）
    distance: np.ndarray      # N，水平中心距（米）
    size: np.ndarray          # 3，[长, 宽, 高] 的中位数（米）


@dataclass
class Tracks:
    t: np.ndarray             # N，time_s（秒）
    dt: float                 # 帧间隔（秒）
    ego_xy: np.ndarray        # N×2，自车右手世界坐标（米）
    ego_heading: np.ndarray   # N，自车朝向（弧度，右手系，逆时针为正）
    roles: Dict[str, RoleTrack]


def _carla_to_rh_xy(p) -> Tuple[float, float]:
    """CARLA 左手世界坐标 → 右手（y 取反）。"""
    return float(p[0]), -float(p[1])


def extract_tracks(records: Sequence[dict], dt: float) -> Tracks:
    """从逐帧记录里取出自车和每个有 role 的目标的轨迹。

    坐标链：目标中心（右手自车坐标 x, y, z）→ y 取反得到 CARLA 自车坐标 → 乘 ego_world 得到
    CARLA 世界坐标 → y 取反得到右手世界坐标。
    """
    n = len(records)
    t = np.array([r["time_s"] for r in records], dtype=float)
    ego_xy = np.zeros((n, 2))
    ego_heading = np.zeros(n)
    role_names = []
    for r in records:
        for lab in r.get("labels", []):
            role = lab.get("role")
            if role and role not in role_names:
                role_names.append(role)
    xy = {k: np.full((n, 2), np.nan) for k in role_names}
    ce = {k: np.full((n, 3), np.nan) for k in role_names}
    dist = {k: np.full(n, np.nan) for k in role_names}
    sizes = {k: [] for k in role_names}
    for i, r in enumerate(records):
        m = np.asarray(r["ego_world"], dtype=float)
        ego_xy[i] = _carla_to_rh_xy(m[:3, 3])
        # CARLA 自车 x 轴在世界里的方向是 m[:3, 0]；转成右手系后求朝向
        ego_heading[i] = math.atan2(-m[1, 0], m[0, 0])
        for lab in r.get("labels", []):
            role = lab.get("role")
            if not role:
                continue
            c = np.asarray(lab["box3d"]["center"], dtype=float)
            world = m @ np.array([c[0], -c[1], c[2], 1.0])
            xy[role][i] = _carla_to_rh_xy(world)
            ce[role][i] = c
            dist[role][i] = lab.get("distance", math.hypot(c[0], c[1]))
            sizes[role].append(lab["box3d"]["size"])
    roles = {k: RoleTrack(k, xy[k], ce[k], dist[k],
                          np.median(np.asarray(sizes[k]), axis=0) if sizes[k] else np.full(3, np.nan))
             for k in role_names}
    return Tracks(t, dt, ego_xy, ego_heading, roles)


# --------------------------------------------------------------------------
# 基本测量
# --------------------------------------------------------------------------
def speed_from_positions(t: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """由位置求水平速度大小（米/秒）：np.gradient 内部点用中心差分，两端用单侧差分。"""
    if len(t) < 2:
        return np.zeros(len(t))
    vx = np.gradient(xy[:, 0], t)
    vy = np.gradient(xy[:, 1], t)
    return np.hypot(vx, vy)


def cruise_speed(t: np.ndarray, v: np.ndarray, t_end: Optional[float] = None, skip_s: float = 0.2) -> Optional[float]:
    """巡航速度：t ∈ [t0 + skip_s, t_end) 内速度的中位数。跳过开头（单侧差分、初速度建立的那一两帧）。"""
    mask = t >= t[0] + skip_s
    if t_end is not None:
        mask &= t < t_end
    mask &= np.isfinite(v)
    return float(np.median(v[mask])) if mask.sum() >= 3 else None


@dataclass
class DecelFit:
    decel_mps2: float       # 拟合斜率的相反数（米/秒²，正值表示减速）
    onset_s: float          # 拟合直线与 v_from 的交点（秒，与输入 t 同一时间轴）
    t_lo: float             # 拟合窗口
    t_hi: float
    n: int                  # 参与拟合的样本数


def fit_deceleration(t: np.ndarray, v: np.ndarray, v_from: float, v_to: float = 0.0,
                     t_min: Optional[float] = None, band: float = 0.1) -> Optional[DecelFit]:
    """拟合从 v_from 减到 v_to 的那段减速（见模块说明第二节）。

    窗口：t ≥ t_min 之后，速度第一次低于 v_from − band·Δv 的样本开始，到第一次低于 v_to + band·Δv
    之前为止的连续一段。样本少于 3 个返回 None。
    """
    dv = v_from - v_to
    if dv <= 0:
        return None
    hi, lo = v_from - band * dv, v_to + band * dv
    idx = np.arange(len(t))
    if t_min is not None:
        idx = idx[t[idx] >= t_min]
    below_hi = idx[v[idx] < hi]
    if len(below_hi) == 0:
        return None
    i0 = below_hi[0]
    rest = idx[idx >= i0]
    below_lo = rest[v[rest] <= lo]
    i1 = below_lo[0] if len(below_lo) else rest[-1] + 1
    sel = np.arange(i0, i1)
    sel = sel[np.isfinite(v[sel])]
    if len(sel) < 3:
        return None
    slope, intercept = np.polyfit(t[sel], v[sel], 1)
    if slope >= 0:
        return None
    onset = (v_from - intercept) / slope
    return DecelFit(-float(slope), float(onset), float(t[sel[0]]), float(t[sel[-1]]), int(len(sel)))


def first_time(t: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """mask 第一次为真的时刻；没有则 None。"""
    hit = np.flatnonzero(mask)
    return float(t[hit[0]]) if len(hit) else None


def interp_at(t: np.ndarray, y: np.ndarray, t_query: Optional[float]) -> Optional[float]:
    """y(t) 在 t_query 处的线性插值（忽略 NaN）；t_query 为 None 或超出范围时返回 None。"""
    if t_query is None:
        return None
    ok = np.isfinite(y)
    if ok.sum() < 2 or t_query < t[ok][0] or t_query > t[ok][-1]:
        return None
    return float(np.interp(t_query, t[ok], y[ok]))


def crossing_time(t: np.ndarray, y: np.ndarray, level: float, falling: bool = True,
                  t_min: Optional[float] = None) -> Optional[float]:
    """y 第一次向下（falling）或向上穿过 level 的时刻，两帧之间线性插值。"""
    for i in range(1, len(t)):
        if t_min is not None and t[i] < t_min:
            continue
        a, b = y[i - 1], y[i]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if (falling and a > level >= b) or (not falling and a < level <= b):
            return float(t[i - 1] + (level - a) / (b - a) * (t[i] - t[i - 1]))
    return None


def resample_path(path: np.ndarray, min_spacing_m: float) -> np.ndarray:
    """只保留与上一个保留点相距 ≥ min_spacing_m 的点（第一个点总保留；跳过 NaN）。"""
    path = path[np.all(np.isfinite(path), axis=1)]
    if len(path) == 0:
        return path
    kept = [path[0]]
    for q in path[1:]:
        if np.hypot(*(q - kept[-1])) >= min_spacing_m:
            kept.append(q)
    return np.asarray(kept)


def project_onto_path(path_xy: np.ndarray, points_xy: np.ndarray,
                      min_spacing_m: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """把点投影到折线（路径）上，返回 (垂足的弧长坐标, 有符号横向距离)，单位米。

    弧长坐标从折线起点量起，沿路径前进方向；横向距离在前进方向左侧为正（右手坐标）。
    用途：路径取自车实际走过的轨迹——自车全程在本车道中心行驶，它就是自车车道中心线。
      * 弧长坐标之差 = 沿自车车道的纵向间距（与生成器的参数定义一致）；
      * 横向距离 = 相对自车车道的横向位置（切入车从 −3.5 m 走到 0）。
    不能用自车坐标系里的 x、y：在半径 40 m 的弯道上，前方 15 m 处同一车道上的点，
    自车坐标 y 就有约 2.8 m 的偏差，x 也比弧长短。
    折线首尾两段向外无限延长，覆盖路径之外的点（前方的目标可能超出自车走过的范围）。
    先把路径按 ≥ min_spacing_m 重采样：自车停车后位置有毫米级抖动，留下的极短末段方向是随机的，
    沿它延长会把前方目标投影到错误的地方（实测把 46 m 外的行人投影成 34 m）。
    0.5 m 间距在半径 40 m 的弯道上：弦与弧的长度差可以忽略；离路径 8 m 的点，垂足位置的离散误差约 5 cm。
    """
    path = resample_path(np.asarray(path_xy, dtype=float), min_spacing_m)
    pts = np.asarray(points_xy, dtype=float)
    coord = np.full(len(pts), np.nan)
    offset = np.full(len(pts), np.nan)
    if len(path) < 2:
        return coord, offset
    a, b = path[:-1], path[1:]
    seg = b - a
    seg_len = np.sqrt(np.maximum((seg ** 2).sum(axis=1), 1e-12))
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    for k, p in enumerate(pts):
        if not np.all(np.isfinite(p)):
            continue
        u = ((p - a) * seg).sum(axis=1) / seg_len ** 2
        lo = np.zeros(len(u)); hi = np.ones(len(u))
        lo[0], hi[-1] = -np.inf, np.inf
        u = np.clip(u, lo, hi)
        foot = a + u[:, None] * seg
        d = np.hypot(*(p - foot).T)
        j = int(np.argmin(d))
        cross = seg[j, 0] * (p[1] - a[j, 1]) - seg[j, 1] * (p[0] - a[j, 0])
        offset[k] = math.copysign(d[j], cross)
        coord[k] = cum[j] + u[j] * seg_len[j]
    return coord, offset


def signed_offset_from_path(path_xy: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    """点到折线的有符号横向距离（米，左正）。见 project_onto_path。"""
    return project_onto_path(path_xy, points_xy)[1]


def path_length(xy: np.ndarray) -> np.ndarray:
    """沿轨迹的累计路程（米），第 0 帧为 0。"""
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def box_overlap_ego_frame(center_ego: np.ndarray, size_obj: np.ndarray,
                          ego_size_m: Tuple[float, float]) -> np.ndarray:
    """逐帧判断目标框与自车框是否重叠（都按与自车轴对齐的矩形近似）。"""
    half_l = (ego_size_m[0] + size_obj[0]) / 2
    half_w = (ego_size_m[1] + size_obj[1]) / 2
    with np.errstate(invalid="ignore"):
        return (np.abs(center_ego[:, 0]) < half_l) & (np.abs(center_ego[:, 1]) < half_w)


def at_scenario_start(t_scn: np.ndarray, y: np.ndarray) -> Optional[float]:
    """y 在场景时间 0 的值：用前两帧线性外推。

    为什么不直接取第 0 帧：DATA_FORMAT 规定第 0 帧已经是场景时间 0.05 s，这一步里各实体已经按初速度走了
    v × 0.05 m。两车速度不同时间距已经变了 Δv × 0.05（切入场景约 0.2 m）；行人静止而自车走了约 0.4 m。
    """
    if len(y) < 2 or not (np.isfinite(y[0]) and np.isfinite(y[1])):
        return None if not np.isfinite(y[0]) else float(y[0])
    slope = (y[1] - y[0]) / (t_scn[1] - t_scn[0])
    return float(y[0] - slope * t_scn[0])


def _nanmin(x) -> Optional[float]:
    x = np.asarray(x, dtype=float)
    return float(np.nanmin(x)) if np.isfinite(x).any() else None


# --------------------------------------------------------------------------
# 沿自车轨迹的纵向/横向
# --------------------------------------------------------------------------
@dataclass
class PathFrame:
    """以自车实际轨迹为参照的"车道坐标"：每个目标逐帧的纵向间距（弧长）和横向位置。"""
    ego_coord: np.ndarray                 # N，自车自己的弧长坐标（≈ 累计路程）
    lon: Dict[str, np.ndarray]            # role → N，目标领先自车的弧长（米，前方为正）
    lat: Dict[str, np.ndarray]            # role → N，目标相对自车轨迹的横向位置（米，左正）


def path_frame(tr) -> PathFrame:
    path = tr.ego_xy
    if path_length(path)[-1] < 1.0:
        # 自车几乎没动（例如测试里静止的自车）：轨迹退化成一个点，用它的朝向补一条 1 m 的直线
        h = tr.ego_heading[0]
        path = np.vstack([path[:1], path[:1] + [math.cos(h), math.sin(h)]])
    # 自车自己的弧长坐标也用投影求，与目标的坐标在同一条重采样折线上，减出来的间距才一致
    ego_coord, _ = project_onto_path(path, tr.ego_xy)
    lon, lat = {}, {}
    for role, rt in tr.roles.items():
        coord, off = project_onto_path(path, rt.xy_world)
        lon[role] = coord - ego_coord
        lat[role] = off
    return PathFrame(ego_coord, lon, lat)


def bumper_gap(lon: np.ndarray, lat: np.ndarray, size_obj: np.ndarray,
               ego_size_m: Tuple[float, float]) -> np.ndarray:
    """近似净距：横向有重叠的帧上 |纵向弧长间距| − 两车半长之和（米）；横向不重叠的帧为 NaN。"""
    half_l = (ego_size_m[0] + size_obj[0]) / 2
    half_w = (ego_size_m[1] + size_obj[1]) / 2
    gap = np.abs(lon) - half_l
    with np.errstate(invalid="ignore"):
        gap[~(np.abs(lat) < half_w)] = np.nan
    return gap


# --------------------------------------------------------------------------
# 分场景的检查
# --------------------------------------------------------------------------
def _end_index(meta: dict, records: Sequence[dict]) -> int:
    """只分析到场景结束的那一帧（含）。优先 meta.scenario.end_frame，否则看 scenario_status。"""
    sc = meta.get("scenario") or {}
    end = sc.get("end_frame")
    if end is None:
        for i, r in enumerate(records):
            status = r.get("scenario_status")
            if status not in (None, "RUNNING"):
                end = i
                break
    return len(records) - 1 if end is None else min(int(end), len(records) - 1)


def _common_rows(tr, pf: PathFrame, role: str, ego_size_m, pred_min_gap=None, pred_collision=None) -> List[Row]:
    rt = tr.roles[role]
    overlap = box_overlap_ego_frame(rt.center_ego, rt.size, ego_size_m)
    rows = [Row(f"最小中心距（自车–{role}）", "m", pred_min_gap, _nanmin(rt.distance),
                "predicted" if pred_min_gap is not None else "", "3D 框中心的水平直线距离")]
    gap = bumper_gap(pf.lon[role], pf.lat[role], rt.size, ego_size_m)
    if np.isfinite(gap).any():
        rows.append(Row(f"最小近似净距（自车–{role}）", "m", None, _nanmin(gap), "",
                        "横向重叠时 |纵向弧长间距| − 半长之和"))
    rows.append(Row(f"疑似碰撞（自车–{role}）", "", pred_collision, bool(np.any(overlap)),
                    "predicted" if pred_collision is not None else "", "轴对齐框是否重叠"))
    return rows


def _time_row(quantity: str, set_value, measured, source="predicted", note="", na_reason="") -> Row:
    """事件时刻的行：时刻太早时不算相对偏差（分母接近 0），只给绝对偏差。"""
    rel_ok = set_value is None or set_value >= MIN_TIME_FOR_REL_DEV_S
    if not rel_ok:
        note = (note + "；" if note else "") + f"设定时刻 < {MIN_TIME_FOR_REL_DEV_S:g} s，只看绝对偏差"
    if measured is None and set_value is not None and not na_reason:
        na_reason = "数据里没有量到这个事件"
    return Row(quantity, "s", set_value, measured, source, note, na_reason, rel_ok)


def _decel_rows(label: str, t_scn, v, v_from: float, v_to: float, set_decel: float,
                pred_onset: Optional[float], t_min=None, onset_source="predicted",
                onset_set=None) -> Tuple[List[Row], Optional[DecelFit]]:
    fit = fit_deceleration(t_scn, v, v_from, v_to, t_min=t_min)
    na = ""
    if fit is None:
        dv = v_from - v_to
        duration = dv / max(set_decel, 1e-6)
        reached = np.any(v[t_scn >= (t_min or t_scn[0])] <= v_to + 0.2 * max(dv, 0.0))
        if reached and duration < 0.25:
            na = f"减速段太短（Δv {dv:.2f} m/s，约 {duration:.2f} s，不到 5 帧），样本不够拟合"
        else:
            na = "没有量到完整的制动段（制动没发生，或场景在减速到一半时结束）"
    onset_val = onset_set if onset_set is not None else pred_onset
    rows = [_time_row(f"{label}制动开始时刻", onset_val, None if fit is None else fit.onset_s,
                      onset_source if onset_val is not None else "", "拟合直线与巡航速度的交点（场景时间）",
                      na_reason=na if onset_val is not None else ""),
            Row(f"{label}平均减速度", "m/s^2", set_decel, None if fit is None else fit.decel_mps2, "param",
                "10%–90% 速度区间的线性拟合", na_reason=na)]
    return rows, fit


def _settled_speed_row(quantity: str, t_scn, v, set_value: float, fit: Optional[DecelFit],
                       v_from: float) -> Row:
    """最终速度：只有在场景结束前 1 s 就已经减到目标速度，"最后 1 s 的中位数"才有意义。"""
    window_start = t_scn[-1] - 1.0
    measured = float(np.median(v[t_scn >= window_start]))
    na = ""
    if fit is None:
        # 拟合不出来不一定是没减速：减速段太短（几帧）也会这样。直接看速度何时降到目标附近
        reached = np.flatnonzero(v <= set_value + 0.2 * max(v_from - set_value, 0.0))
        if len(reached) == 0 or t_scn[reached[0]] > window_start:
            na = "没有量到减速段，场景结束时还没开始或没减完"
    else:
        t_reach = fit.onset_s + (v_from - set_value) / max(fit.decel_mps2, 1e-6)
        if t_reach > window_start:
            na = f"按实测减速度要到 {t_reach:.2f} s 才减到目标速度，晚于统计窗口起点 {window_start:.2f} s"
    return Row(quantity, "m/s", set_value, measured, "param", "最后 1 s 中位数", na_reason=na)


def _prediction(logical, params, site, network):
    try:
        return logical.predict(params, site, network)
    except Exception:   # 选址不合法等：没有预测也能做实测
        return None


def check_conformance(meta: dict, records: Sequence[dict], ego_size_m=DEFAULT_EGO_SIZE_M,
                      site=None, network=None) -> List[Row]:
    """按 meta["scenario"]["name"] 选择要量的量，返回设定值/实测值表。

    site：场景选址（scenarios.logical.Site）。不给时用 meta["scenario"]["site"]，再没有就用逻辑场景的
    默认选址（只影响"预测"那几行）。network：路网；不给时 Town10HD_Opt 的道路 10/1/5 用内置几何，
    预测照样考虑弯道。
    """
    from . import logical as lg   # 延迟导入：只做测量时不需要 scenariogeneration

    sc = meta.get("scenario") or {}
    name, params = sc.get("name"), dict(sc.get("params") or {})
    if site is None and sc.get("site"):
        site = lg.Site(**sc["site"])
    dt = float(meta.get("fixed_delta_s", 0.05))
    end = _end_index(meta, records)
    recs = list(records[:end + 1])
    tr = extract_tracks(recs, dt)
    pf = path_frame(tr)
    # 场景时间 = time_s + fixed_delta_s（DATA_FORMAT：第 0 帧已经是场景的第一个步长）
    t_scn = tr.t + dt
    v_ego = speed_from_positions(tr.t, tr.ego_xy)

    rows: List[Row] = []
    logical = lg.LOGICAL_SCENARIOS.get(name)
    if logical is None:
        for role in tr.roles:
            rows += _common_rows(tr, pf, role, ego_size_m)
        return rows
    known = {s.name for s in logical.params}
    p = logical.complete({k: v for k, v in params.items() if k in known})
    pred = _prediction(logical, p, site, network)
    pe = pred.events if pred is not None else {}

    def roleget(role):
        if role not in tr.roles:
            raise KeyError(f"数据里没有 role={role!r} 的目标（有：{sorted(tr.roles)}）")
        return tr.roles[role]

    if name == "lead_brake":
        lead = roleget("lead")
        v_lead = speed_from_positions(tr.t, lead.xy_world)
        v0 = p["ego_speed_mps"]
        cruise_end = p["brake_time_s"]
        ego_cruise = cruise_speed(t_scn, v_ego, cruise_end)
        lead_cruise = cruise_speed(t_scn, v_lead, cruise_end)
        rows += [Row("自车巡航速度", "m/s", v0, ego_cruise, "param", "位置差分"),
                 Row("前车巡航速度", "m/s", v0, lead_cruise, "param", "位置差分"),
                 Row("初始纵向间距", "m", p["initial_gap_m"], at_scenario_start(t_scn, pf.lon["lead"]), "param",
                     "沿自车轨迹的弧长，中心到中心；外推到场景时间 0")]
        r, lead_fit = _decel_rows("前车", t_scn, v_lead, lead_cruise or v0, 0.0, p["lead_decel_mps2"], None,
                                  onset_source="param", onset_set=p["brake_time_s"])
        rows += r
        r, ego_fit = _decel_rows("自车", t_scn, v_ego, ego_cruise or v0, 0.0, p["ego_decel_mps2"],
                                 pe.get("ego_brake_start"), t_min=None if lead_fit is None else lead_fit.onset_s)
        rows.append(r[0])
        rows.append(Row("自车开始制动时的中心距", "m", p["ego_brake_gap_m"],
                        interp_at(t_scn, lead.distance, None if ego_fit is None else ego_fit.onset_s), "param",
                        "中心直线距离（SR 按它触发）", na_reason=r[1].na_reason))
        rows.append(r[1])
        rows += _common_rows(tr, pf, "lead", ego_size_m, pred.min_center_gap_m if pred else None,
                             pred.collision if pred else None)

    elif name == "cut_in":
        cut = roleget("cutter")
        v_cut = speed_from_positions(tr.t, cut.xy_world)
        cutter_speed = lg.CutIn.cutter_speed_mps(p)
        final_cut = lg.CutIn.cutter_final_speed_mps(p)
        offset = pf.lat["cutter"]
        y0 = float(np.nanmedian(offset[:10]))
        # 横向进度 = |offset − y0| / |y0|：3% 算开始横移，50% 是越过车道分界线，97% 算变道完成
        # （与 logical.CutIn 的预测用同样的阈值；3% ≈ 0.1 m，远大于自车轨迹约 2 cm 的摆动）
        progress = np.abs(offset - y0) / max(abs(y0), 1e-6)
        lc_start = crossing_time(t_scn, progress, 0.03, falling=False)
        lc_end = crossing_time(t_scn, progress, 0.97, falling=False, t_min=lc_start)
        lc_dist = None
        if lc_start is not None and lc_end is not None:
            # 纵向距离：切入车在自车轨迹上的弧长坐标的增量（不用切入车自己的路程，那里含横向分量）
            cut_coord = pf.lon["cutter"] + pf.ego_coord
            lc_dist = interp_at(t_scn, cut_coord, lc_end) - interp_at(t_scn, cut_coord, lc_start)
        lc_na = "" if lc_end is not None else "数据里横向进度没有走到 97%（变道没完成）"
        lon = pf.lon["cutter"]
        ego_cruise = cruise_speed(t_scn, v_ego, pe.get("ego_brake_start") or lc_start)
        cut_cruise = cruise_speed(t_scn, v_cut, lc_start)
        rows += [Row("自车巡航速度", "m/s", p["ego_speed_mps"], ego_cruise, "param", "位置差分"),
                 Row("切入车巡航速度", "m/s", cutter_speed, cut_cruise, "param", "自车速度 + Δv；位置差分"),
                 Row("切入车初始领先量", "m", p["cutter_start_ahead_m"], at_scenario_start(t_scn, lon), "param",
                     "沿自车轨迹的弧长（切入车投影到自车轨迹上）；外推到场景时间 0"
                     + ("；设定值接近 0，只看绝对偏差" if abs(p["cutter_start_ahead_m"]) < MIN_DISTANCE_FOR_REL_DEV_M else ""),
                     rel_ok=abs(p["cutter_start_ahead_m"]) >= MIN_DISTANCE_FOR_REL_DEV_M),
                 Row("切入车初始横向位置", "m", None, y0, "", "相对自车轨迹，左正"),
                 _time_row("变道开始时刻", pe.get("lane_change_start"), lc_start, note="横向进度 3%",
                           na_reason="" if lc_start is not None else "切入车没有横移"),
                 Row("变道开始时的纵向间距", "m", p["cut_in_gap_m"], interp_at(t_scn, lon, lc_start), "param",
                     "沿自车轨迹的弧长；横向进度 3% 时", na_reason="" if lc_start is not None else "切入车没有横移"),
                 _time_row("变道结束时刻", pe.get("lane_change_end"), lc_end, note="横向进度 97%", na_reason=lc_na),
                 Row("变道结束时的纵向间距", "m", None, interp_at(t_scn, lon, lc_end), "", na_reason=lc_na),
                 Row("变道纵向距离", "m", p["lane_change_distance_m"], lc_dist, "nominal",
                     "SR 实现偏差：实际横移（3%→97%）的纵向距离与名义值不成稳定比例，取决于弯道位置和车速",
                     na_reason=lc_na)]
        r, cut_fit = _decel_rows("切入车", t_scn, v_cut, cut_cruise or cutter_speed, final_cut,
                                 p["cutter_decel_mps2"], pe.get("cutter_brake_start"), t_min=lc_start)
        if cut_fit is not None and cut_fit.decel_mps2 > 1.1 * p["cutter_decel_mps2"]:
            # 实测：直线上制动（前车急刹）只比设定大 2%–4%，切入车在变道后紧接着制动时大 8%–43%。
            # 可能原因（未证实）：变道后车身朝向还在摆动，速度方向与车头不一致，轮胎侧滑损失速度；
            # 控制器按"当前实测速度 − max_decel × dt"限幅，侧滑损失就叠加在设定减速度上
            gap = cut_fit.onset_s - lc_end if lc_end is not None else float("nan")
            r[1].note += f"；实测明显大于设定：制动在横移完成后 {gap:.2f} s 开始，疑与变道后的侧滑叠加有关"
        rows += r
        rows.append(_settled_speed_row("切入车最终速度", t_scn, v_cut, final_cut, cut_fit, cut_cruise or cutter_speed))
        ego_final = min(p["ego_speed_mps"], final_cut)
        r, ego_fit = _decel_rows("自车", t_scn, v_ego, ego_cruise or p["ego_speed_mps"], ego_final,
                                 p["ego_decel_mps2"], pe.get("ego_brake_start"),
                                 t_min=None if cut_fit is None else cut_fit.onset_s)
        reaction = None if (ego_fit is None or cut_fit is None) else ego_fit.onset_s - cut_fit.onset_s
        reaction_note = "两车制动开始时刻之差；触发按帧（±0.05 s）判断"
        if cut_fit is not None and cut_fit.decel_mps2 > 1.05 * p["cutter_decel_mps2"]:
            reaction_note += (f"；切入车实际减速度 {cut_fit.decel_mps2:.2f} 比设定大，速度阈值提前达到，"
                              f"按实际减速度换算应为 {p['cutter_decel_mps2'] * p['ego_reaction_s'] / cut_fit.decel_mps2:.3f} s")
        rows += [r[0], Row("自车反应时间", "s", p["ego_reaction_s"], reaction, "param", reaction_note,
                           na_reason="" if reaction is not None else "两车的制动段没有都量到"), r[1]]
        rows.append(_settled_speed_row("自车最终速度", t_scn, v_ego, ego_final, ego_fit, ego_cruise or p["ego_speed_mps"]))
        rows += _common_rows(tr, pf, "cutter", ego_size_m, pred.min_center_gap_m if pred else None,
                             pred.collision if pred else None)

    elif name == "pedestrian_crossing":
        w = roleget("walker")
        v_w = speed_from_positions(tr.t, w.xy_world)
        moving = v_w > 0.1
        t_start = first_time(t_scn, moving)
        steady = v_w >= 0.5 * np.nanpercentile(v_w, 95) if np.isfinite(v_w).any() else moving
        walker_speed = float(np.median(v_w[steady & moving])) if np.any(steady & moving) else None
        ego_cruise = cruise_speed(t_scn, v_ego, pe.get("ego_brake_start"))
        lon = pf.lon["walker"]
        rows += [Row("自车巡航速度", "m/s", p["ego_speed_mps"], ego_cruise, "param", "位置差分"),
                 Row("行人初始纵向距离", "m", p["walker_ahead_m"], at_scenario_start(t_scn, lon), "param",
                     "沿自车轨迹的弧长（行人投影到自车轨迹上）；外推到场景时间 0"),
                 _time_row("行人起步时刻", pe.get("walker_start"), t_start, note="速度首次 > 0.1 m/s"),
                 Row("行人起步时的中心距", "m", p["trigger_distance_m"], interp_at(t_scn, w.distance, t_start), "param",
                     "中心直线距离；行人有约 0.5 s 的起步加速，此刻已略晚于触发"),
                 Row("行人横穿速度", "m/s", p["walker_speed_mps"], walker_speed, "param", "稳定行走段的中位数",
                     na_reason="" if walker_speed is not None else "行人没有走起来")]
        r, ego_fit = _decel_rows("自车", t_scn, v_ego, ego_cruise or p["ego_speed_mps"], 0.0,
                                 p["ego_decel_mps2"], pe.get("ego_brake_start"), t_min=t_start)
        rows.append(r[0])
        rows.append(Row("自车开始制动时的中心距", "m", p["ego_brake_distance_m"],
                        interp_at(t_scn, w.distance, None if ego_fit is None else ego_fit.onset_s), "param",
                        "中心直线距离（SR 按它触发）", na_reason=r[1].na_reason))
        rows.append(r[1])
        t_stop = first_time(t_scn, (v_ego < 0.1) & (t_scn > (ego_fit.onset_s if ego_fit else t_scn[0])))
        rows.append(_time_row("自车停止时刻", pe.get("ego_stop"), t_stop, note="速度首次 < 0.1 m/s"))
        rows.append(Row("停车时行人的纵向距离", "m", None, interp_at(t_scn, lon, t_stop), "",
                        "沿自车轨迹的弧长"))
        rows += _common_rows(tr, pf, "walker", ego_size_m, pred.min_center_gap_m if pred else None,
                             pred.collision if pred else None)

    # 场景结束：SR 的停止信号逐层传递，end_frame 比 StopTrigger 成立晚一两帧
    sc_end = sc.get("end_frame")
    rows.append(_time_row("场景结束时刻", p.get("duration_s"),
                          None if sc_end is None else float(t_scn[min(int(sc_end), len(t_scn) - 1)]), "param",
                          f"end_frame={sc_end}，end_reason={sc.get('end_reason')}"))
    return rows
