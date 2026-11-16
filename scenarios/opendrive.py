"""OpenDRIVE（.xodr）路网的最小读取器。纯 Python + NumPy + 标准库 xml，不依赖 CARLA。

为什么要自己读 OpenDRIVE：OpenSCENARIO 里的位置用 OpenDRIVE 的道路坐标写
（LanePosition: roadId、laneId、s），要为场景选址、要检查一个位置在世界里到底在哪，
就得懂这套坐标。这里只实现 V1 用得到的部分，并用 CARLA 自己的换算结果做了验证
（scripts/04_export_opendrive.py）。

一、参考线（reference line）
    每条道路（road）有一条参考线，由若干段几何首尾相接组成。每段几何（<geometry>）给出：
        s       这一段的起点在整条参考线上的弧长（米）
        x, y    起点的坐标（米，OpenDRIVE 惯性坐标系）
        hdg     起点处的朝向（弧度，从 +x 轴逆时针量）
        length  这一段的长度（米）
    以及几何类型：line（直线）、arc（定曲率圆弧）、spiral（回旋线，曲率线性变化）、
    poly3 / paramPoly3（三次多项式曲线）。这里实现 line 和 arc，其余类型抛 NotImplementedError。

二、s/t 坐标
    s 是沿参考线的弧长（从道路起点量起），t 是垂直于参考线的横向偏移，**t 向左为正**
    （"左"指面朝 s 增大的方向时的左手边）。道路上任意一点都可以写成 (s, t)。
    参考线上 s 处的朝向是 hdg(s)，指向左侧的单位法向量就是 (-sin hdg, cos hdg)，所以
        x = x_ref(s) - t · sin(hdg),  y = y_ref(s) + t · cos(hdg)

三、车道编号
    参考线本身是 0 号车道（宽度为 0，只是一条分界线）。
    左侧（t > 0 一侧）的车道编号为正：1, 2, …，离参考线越远编号越大；
    右侧（t < 0 一侧）为负：-1, -2, …。
    在靠右行驶（RHT，道路属性 rule 缺省即为 RHT）的地图里，负编号车道的行驶方向
    与 s 增大的方向相同，正编号车道相反（行驶朝向 = hdg + 180°）。
    车道还有类型 type：driving（行车道）、sidewalk（人行道）、shoulder（路肩）、none 等。
    场景里车辆只放在 driving 车道上。

四、车道段（laneSection）
    车道的数量和宽度可以沿道路变化（例如进路口前多出一条转弯车道）。
    一条道路有若干车道段，每个车道段从某个 s 开始生效，直到下一个车道段开始。

五、车道宽度
    每条车道的宽度是一组记录 <width sOffset a b c d>，每条记录从
    "车道段起点 + sOffset" 开始生效，宽度是三次多项式：
        width(ds) = a + b·ds + c·ds² + d·ds³
    其中 ds 是到这条 width 记录起点的距离（米）。

六、laneOffset
    参考线和 0 号车道（车道中心分界线）之间可以有横向偏移，也是三次多项式
    <laneOffset s a b c d>，ds 从这条记录的 s 量起。所有车道都随之整体平移。

七、路口（junction）
    路口内的每一条可行驶路径（例如"从南进来左转"）是一条单独的"连接道路"
    （connecting road），它的 junction 属性是所属路口的 id；普通道路的 junction = -1。
    场景选址时一般避开连接道路：它们很短，而且多条路径在空间上互相重叠。

八、坐标系（实测结论见下）
    OpenDRIVE 是右手系：x 东、y 北、z 上，角度逆时针为正。
    CARLA（Unreal）是左手系：x 前、y 右、z 上，yaw 从 +x 转向 +y 为正。
    换算是 y 取反，朝向角也取反：
        x_carla = x_odr,  y_carla = -y_odr,  yaw_carla = -hdg_odr
    实测（scripts/04_export_opendrive.py，Town10HD_Opt，CARLA 0.9.16）：
    在全部 23 条非路口道路的全部行车道上每 2 m 取一个点（共 1600 个），本模块的
    lane_center_point + opendrive_to_carla 与 CARLA 的 get_waypoint_xodr 相比，
    水平位置误差最大 2.6e-5 m、中位数 4e-6 m（CARLA 的 Location 是 float32，这就是它的精度），
    朝向误差最大 4.2e-5°。所以"y 取反、角度取反"是对的。
    正编号车道上 CARLA waypoint 的 yaw = -(hdg + 180°)：waypoint 朝向是车道的行驶方向，
    不是参考线方向。
    覆盖范围：非路口道路 18–21 有常数 laneOffset = -4 m，也在比较之列。另外临时把 85 条
    路口内道路（有 11 条宽度记录沿 s 变化，58 条道路 laneOffset 非零）每 0.5 m 比较一次，
    5720 个点最大误差 2.1e-5 m、4.9e-5°——说明 CARLA 的 waypoint 朝向同样用参考线朝向，
    没有计入变宽带来的微小偏角（与 lane_center_point 的近似一致）。
    Town10HD 每条路只有一个车道段，车道段切换只由单元测试检查。

本文件不处理：高程（elevation）和横坡（superelevation）——只算水平位置；
spiral / poly3 / paramPoly3 几何；用 <border> 而不是 <width> 定义的车道；车道级限速。
"""
from __future__ import annotations

import bisect
import math
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 限速单位 → 米/秒。OpenDRIVE 1.4 允许 m/s、mph、km/h 三种。
_SPEED_UNIT_TO_MPS = {"m/s": 1.0, "mph": 0.44704, "km/h": 1.0 / 3.6}

# 判断"s 落在道路范围内"时容许的数值误差（米）。.xodr 里的长度是十进制文本，
# 各段几何长度之和与道路 length 之间会差 1e-9 量级。
_S_TOL_M = 1e-6


# --------------------------------------------------------------------------
# 三次多项式记录：width、laneOffset 都是这种形式
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Poly3:
    """value(ds) = a + b·ds + c·ds² + d·ds³，从 start_m 开始生效。

    start_m 的含义取决于用途：width 记录里是相对车道段起点的 sOffset，
    laneOffset 记录里是道路上的绝对 s。调用方负责算出 ds。
    """
    start_m: float
    a: float
    b: float
    c: float
    d: float

    def value(self, ds: float) -> float:
        # Horner 形式，少做乘法，也更稳定
        return self.a + ds * (self.b + ds * (self.c + ds * self.d))


def _active_record(records: List[Poly3], pos_m: float) -> Optional[Poly3]:
    """在按 start_m 升序排列的记录里，找 pos_m 处生效的那一条（start_m <= pos_m 的最后一条）。

    pos_m 比第一条记录还靠前时（规范上不应出现，但数值误差可能导致）用第一条。
    """
    if not records:
        return None
    starts = [r.start_m for r in records]
    i = bisect.bisect_right(starts, pos_m + _S_TOL_M) - 1
    return records[max(i, 0)]


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    """参考线上的一段几何。kind 是 XML 里的标签名：line / arc / spiral / poly3 / paramPoly3。

    curvature 只对 arc 有意义（1/米，正值左转、负值右转），其他类型为 0。
    """
    s: float
    x: float
    y: float
    hdg: float  # 弧度
    length: float
    kind: str
    curvature: float = 0.0

    def point_at(self, ds: float) -> Tuple[float, float, float]:
        """本段起点之后 ds 米处的 (x, y, hdg)，OpenDRIVE 坐标系。"""
        if self.kind == "line":
            # 直线：沿起点朝向走 ds 米，朝向不变
            return (self.x + ds * math.cos(self.hdg),
                    self.y + ds * math.sin(self.hdg),
                    self.hdg)
        if self.kind == "arc":
            k = self.curvature
            if k == 0.0:
                # 曲率为 0 的圆弧退化成直线（半径无穷大），单独处理避免除以 0
                return (self.x + ds * math.cos(self.hdg),
                        self.y + ds * math.sin(self.hdg),
                        self.hdg)
            # 圆弧公式推导：
            #   定曲率 k 意味着朝向随弧长线性变化：hdg(ds) = hdg0 + k·ds。
            #   起点处朝向是 (cos hdg0, sin hdg0)，左侧法向是 (-sin hdg0, cos hdg0)。
            #   k > 0 向左转，圆心在起点左侧 1/k 处：
            #       C = (x0 - sin(hdg0)/k,  y0 + cos(hdg0)/k)
            #   （k < 0 时 1/k 为负，同一个式子自动把圆心放到右侧——向右转。）
            #   圆上一点相对圆心的向量，总是"当前朝向的右侧法向 × 半径"，即
            #       P - C = (sin(hdg)/k, -cos(hdg)/k)
            #   代入 hdg = hdg0 + k·ds：
            #       x = x0 + (sin(hdg0 + k·ds) - sin(hdg0)) / k
            #       y = y0 - (cos(hdg0 + k·ds) - cos(hdg0)) / k
            #   检查：ds → 0 时 x ≈ x0 + ds·cos(hdg0)，y ≈ y0 + ds·sin(hdg0)，与直线一致。
            hdg = self.hdg + k * ds
            return (self.x + (math.sin(hdg) - math.sin(self.hdg)) / k,
                    self.y - (math.cos(hdg) - math.cos(self.hdg)) / k,
                    hdg)
        raise NotImplementedError(
            f"几何类型 '{self.kind}'（起点 s={self.s:.3f} m）尚未实现；"
            "本模块只支持 line 和 arc。需要时再加 spiral（Fresnel 积分）或 paramPoly3。"
        )


@dataclass(frozen=True)
class Lane:
    """一条车道。widths 按 sOffset 升序；0 号车道没有宽度记录（宽度恒为 0）。"""
    id: int
    type: str
    widths: List[Poly3] = field(default_factory=list)


@dataclass(frozen=True)
class LaneSection:
    """车道段：从道路上的 s（米）开始生效，直到下一个车道段。lanes 以车道 id 为键。"""
    s: float
    lanes: Dict[int, Lane]

    def width(self, lane_id: int, s: float) -> float:
        """车道 lane_id 在道路 s 处的宽度（米）。s 必须落在本车道段内（由调用方保证）。"""
        lane = self.lanes.get(lane_id)
        if lane is None:
            raise KeyError(f"车道段 s={self.s:.3f} m 里没有车道 {lane_id}")
        # width 记录的 sOffset 是相对车道段起点的，所以先换成段内距离
        rec = _active_record(lane.widths, s - self.s)
        if rec is None:
            return 0.0  # 0 号车道，或用 <border> 定义的车道（本模块不支持，按 0 处理）
        return rec.value(s - self.s - rec.start_m)


@dataclass(frozen=True)
class RoadLink:
    """道路首尾连到哪里：element_type 是 "road" 或 "junction"；contact_point 是 "start"/"end"（连到路口时为 None）。"""
    element_type: str
    element_id: int
    contact_point: Optional[str] = None


@dataclass
class Road:
    """一条道路。所有 s 都是沿参考线的弧长（米），坐标都是 OpenDRIVE 坐标系。"""
    id: int
    name: str
    length: float
    junction: int  # -1 表示不在路口内
    geometries: List[Geometry]
    lane_sections: List[LaneSection]
    lane_offsets: List[Poly3] = field(default_factory=list)
    predecessor: Optional[RoadLink] = None
    successor: Optional[RoadLink] = None
    speed_limit_mps: Optional[float] = None  # 第一条 <type><speed> 记录；没有则为 None
    rule: str = "RHT"  # 靠右（RHT）或靠左（LHT）行驶

    @property
    def in_junction(self) -> bool:
        return self.junction != -1

    # ---- 参考线 ---------------------------------------------------------
    def _check_s(self, s: float) -> float:
        if s < -_S_TOL_M or s > self.length + _S_TOL_M:
            raise ValueError(f"道路 {self.id} 长 {self.length:.3f} m，s={s:.3f} m 超出范围")
        return min(max(s, 0.0), self.length)

    def reference_point(self, s: float) -> Tuple[float, float, float]:
        """参考线上弧长 s 处的 (x, y, hdg)：OpenDRIVE 坐标系，米、米、弧度。"""
        s = self._check_s(s)
        # 找到 s 所在的那段几何：起点 s <= 当前 s 的最后一段。
        # 恰好落在两段交界处时取后一段（两段在交界处位置和朝向相同，结果一样）。
        starts = [g.s for g in self.geometries]
        i = max(bisect.bisect_right(starts, s) - 1, 0)
        g = self.geometries[i]
        return g.point_at(s - g.s)

    # ---- 车道 -----------------------------------------------------------
    def lane_section_at(self, s: float) -> LaneSection:
        """s 处生效的车道段。恰好在两段交界处时取后一段（新车道段"从 s 开始生效"）。"""
        s = self._check_s(s)
        starts = [sec.s for sec in self.lane_sections]
        i = max(bisect.bisect_right(starts, s + _S_TOL_M) - 1, 0)
        return self.lane_sections[i]

    def lane_width(self, lane_id: int, s: float) -> float:
        """车道 lane_id 在 s 处的宽度（米）。"""
        return self.lane_section_at(s).width(lane_id, self._check_s(s))

    def lane_offset(self, s: float) -> float:
        """laneOffset(s)：0 号车道相对参考线的横向偏移（米，向左为正）。没有记录则为 0。"""
        rec = _active_record(self.lane_offsets, s)
        return 0.0 if rec is None else rec.value(s - rec.start_m)

    def lane_center_t(self, lane_id: int, s: float) -> float:
        """车道中心线在 s 处的横向偏移 t（米，左正右负）。

        从 0 号车道（= 参考线 + laneOffset）出发向外"跨过"车道：
            t = laneOffset(s) ± (内侧所有车道宽度之和 + 本车道宽度的一半)
        左侧（id > 0）取 +，右侧（id < 0）取 -。lane_id = 0 返回 0 号车道本身的位置。
        """
        s = self._check_s(s)
        section = self.lane_section_at(s)
        if lane_id not in section.lanes:
            raise KeyError(f"道路 {self.id} 在 s={s:.3f} m 处没有车道 {lane_id}")
        offset = self.lane_offset(s)
        if lane_id == 0:
            return offset
        sign = 1 if lane_id > 0 else -1
        # 内侧车道：左侧是 1..id-1，右侧是 -1..id+1
        inner = sum(section.width(sign * k, s) for k in range(1, abs(lane_id)))
        return offset + sign * (inner + 0.5 * section.width(lane_id, s))

    def lane_center_point(self, lane_id: int, s: float) -> Tuple[float, float, float]:
        """车道中心在 s 处的 (x, y, hdg)：OpenDRIVE 坐标系，米、米、弧度。

        hdg 是参考线在 s 处的朝向，不是车道的行驶方向（正编号车道的行驶方向要再加 180°，
        见 driving_direction）。
        近似：车道宽度或 laneOffset 沿 s 变化时，车道中心线相对参考线有一个微小的偏角
        atan(dt/ds)，这里忽略它。宽度线性变化 0.5 m / 50 m 时偏角约 0.6°；
        Town10HD 的宽度和 laneOffset 全是常数，所以实测朝向误差接近 0。
        """
        x_ref, y_ref, hdg = self.reference_point(s)
        t = self.lane_center_t(lane_id, s)
        # 左侧法向 (-sin hdg, cos hdg) 乘以 t
        return x_ref - t * math.sin(hdg), y_ref + t * math.cos(hdg), hdg

    def driving_direction(self, lane_id: int) -> int:
        """车道的行驶方向相对 s 增大方向：+1 同向，-1 反向。

        靠右行驶（RHT）时右侧（负编号）车道顺着 s 走，左侧（正编号）逆着 s 走；
        靠左行驶（LHT）正好相反。0 号车道没有行驶方向。
        """
        if lane_id == 0:
            raise ValueError("0 号车道是参考线，没有行驶方向")
        same_as_s = lane_id < 0
        if self.rule == "LHT":
            same_as_s = not same_as_s
        return 1 if same_as_s else -1

    def driving_lane_ids(self) -> List[int]:
        """在每一个车道段里都是 driving 类型的车道 id。

        为什么要求"每一段都是"：场景要在这条路上开一段距离，如果某条车道在中途消失或变成路肩，
        车开过去就会出问题。按 |id| 从小到大（靠近中线的在前），右侧在前。
        """
        common = None
        for sec in self.lane_sections:
            ids = {lid for lid, lane in sec.lanes.items() if lane.type == "driving"}
            common = ids if common is None else common & ids
        return sorted(common or (), key=lambda i: (i > 0, abs(i)))


@dataclass(frozen=True)
class DrivingSite:
    """场景候选位置：一条非路口道路及其全程可用的行车道。"""
    road_id: int
    name: str
    length_m: float
    lanes_with_s: List[int]     # 行驶方向与 s 同向的行车道
    lanes_against_s: List[int]  # 行驶方向与 s 反向的行车道
    speed_limit_mps: Optional[float]


@dataclass
class RoadNetwork:
    roads: Dict[int, Road]
    junction_ids: List[int]
    header: Dict[str, str] = field(default_factory=dict)

    @property
    def num_junctions(self) -> int:
        return len(self.junction_ids)

    def summary(self) -> dict:
        """路网统计：道路数、路口内道路数、路口数、各几何类型的段数、各车道类型的数量。

        车道按"车道段里出现一次算一次"计数，0 号车道不计（它不是真正的车道）。
        """
        geometry_kinds: Counter = Counter()
        lane_types: Counter = Counter()
        for road in self.roads.values():
            geometry_kinds.update(g.kind for g in road.geometries)
            for sec in road.lane_sections:
                lane_types.update(l.type for lid, l in sec.lanes.items() if lid != 0)
        return {
            "num_roads": len(self.roads),
            "num_junction_roads": sum(r.in_junction for r in self.roads.values()),
            "num_junctions": self.num_junctions,
            "total_length_m": sum(r.length for r in self.roads.values()),
            "geometry_kinds": dict(geometry_kinds.most_common()),
            "lane_types": dict(lane_types.most_common()),
        }

    def find_driving_sites(self, min_length_m: float,
                           min_driving_lanes_same_direction: int = 1) -> List[DrivingSite]:
        """为场景选址：不在路口内、长度 >= min_length_m、且某个行驶方向上至少有
        min_driving_lanes_same_direction 条全程可用行车道的道路。按长度从长到短排序。

        选址用的经验：以 30 km/h（8.3 m/s）开 10 秒要 83 m，自车前后还要留出放其他车的距离；
        跨越多条道路的路线也可以，但单条长路最简单，坐标也最好验证。
        """
        sites = []
        for road in self.roads.values():
            if road.in_junction or road.length < min_length_m:
                continue
            lanes = road.driving_lane_ids()
            with_s = [i for i in lanes if road.driving_direction(i) > 0]
            against_s = [i for i in lanes if road.driving_direction(i) < 0]
            if max(len(with_s), len(against_s)) < min_driving_lanes_same_direction:
                continue
            sites.append(DrivingSite(road.id, road.name, road.length, with_s, against_s,
                                     road.speed_limit_mps))
        sites.sort(key=lambda site: (-site.length_m, site.road_id))
        return sites


# --------------------------------------------------------------------------
# 坐标换算
# --------------------------------------------------------------------------
def opendrive_to_carla(x: float, y: float, hdg_rad: float) -> Tuple[float, float, float]:
    """OpenDRIVE 坐标 (x, y, hdg 弧度) → CARLA 世界坐标 (x, y, yaw 度)。

    OpenDRIVE 右手系（y 北，角度逆时针为正）→ CARLA 左手系（y 向"右"，yaw 顺时针为正，俯视时）：
    y 取反，角度取反。yaw 归一化到 (-180°, 180°]。
    注意 hdg 传什么方向就得到什么方向：要得到车辆朝向，先把正编号车道（RHT）的 hdg 加 π，
    即 hdg_drive = hdg + (0 if road.driving_direction(lane) > 0 else π)。
    """
    yaw_deg = -math.degrees(hdg_rad)
    yaw_deg = (yaw_deg + 180.0) % 360.0 - 180.0  # 落到 [-180, 180)
    if yaw_deg == -180.0:
        yaw_deg = 180.0
    return x, -y, yaw_deg


# --------------------------------------------------------------------------
# 解析
# --------------------------------------------------------------------------
def _f(elem: ET.Element, name: str, default: float = 0.0) -> float:
    value = elem.get(name)
    return default if value is None else float(value)


def _poly3(elem: ET.Element, start_attr: str) -> Poly3:
    return Poly3(_f(elem, start_attr), _f(elem, "a"), _f(elem, "b"), _f(elem, "c"), _f(elem, "d"))


def _parse_link(elem: Optional[ET.Element]) -> Optional[RoadLink]:
    if elem is None:
        return None
    return RoadLink(elem.get("elementType", ""), int(elem.get("elementId", "-1")),
                    elem.get("contactPoint"))


def _parse_geometry(elem: ET.Element) -> Geometry:
    # <geometry> 下恰好有一个子元素，标签名就是几何类型
    children = list(elem)
    if not children:
        raise ValueError(f"<geometry s={elem.get('s')}> 没有几何类型子元素")
    shape = children[0]
    curvature = _f(shape, "curvature") if shape.tag == "arc" else 0.0
    return Geometry(_f(elem, "s"), _f(elem, "x"), _f(elem, "y"), _f(elem, "hdg"),
                    _f(elem, "length"), shape.tag, curvature)


def _parse_lane_section(elem: ET.Element) -> LaneSection:
    lanes: Dict[int, Lane] = {}
    for side in ("left", "center", "right"):
        side_elem = elem.find(side)
        if side_elem is None:
            continue
        for lane_elem in side_elem.findall("lane"):
            widths = sorted((_poly3(w, "sOffset") for w in lane_elem.findall("width")),
                            key=lambda p: p.start_m)
            lane_id = int(lane_elem.get("id"))
            lanes[lane_id] = Lane(lane_id, lane_elem.get("type", "none"), widths)
    return LaneSection(_f(elem, "s"), lanes)


def _parse_speed_limit(road_elem: ET.Element) -> Optional[float]:
    for type_elem in road_elem.findall("type"):
        speed = type_elem.find("speed")
        if speed is None:
            continue
        try:
            value = float(speed.get("max", ""))
        except ValueError:
            return None  # "no limit" / "undefined"
        return value * _SPEED_UNIT_TO_MPS.get(speed.get("unit", "m/s"), 1.0)
    return None


def _parse_road(elem: ET.Element) -> Road:
    plan_view = elem.find("planView")
    geometries = sorted((_parse_geometry(g) for g in plan_view.findall("geometry")),
                        key=lambda g: g.s) if plan_view is not None else []
    lanes_elem = elem.find("lanes")
    sections = sorted((_parse_lane_section(ls) for ls in lanes_elem.findall("laneSection")),
                      key=lambda sec: sec.s) if lanes_elem is not None else []
    offsets = sorted((_poly3(o, "s") for o in lanes_elem.findall("laneOffset")),
                     key=lambda p: p.start_m) if lanes_elem is not None else []
    link = elem.find("link")
    return Road(
        id=int(elem.get("id")),
        name=elem.get("name", ""),
        length=_f(elem, "length"),
        junction=int(elem.get("junction", "-1")),
        geometries=geometries,
        lane_sections=sections,
        lane_offsets=offsets,
        predecessor=_parse_link(link.find("predecessor")) if link is not None else None,
        successor=_parse_link(link.find("successor")) if link is not None else None,
        speed_limit_mps=_parse_speed_limit(elem),
        rule=elem.get("rule", "RHT"),
    )


def parse_opendrive(xml_text: str) -> RoadNetwork:
    """从 .xodr 文本解析路网。"""
    root = ET.fromstring(xml_text)
    if root.tag != "OpenDRIVE":
        raise ValueError(f"根元素是 <{root.tag}>，不是 <OpenDRIVE>")
    roads = {}
    for road_elem in root.findall("road"):
        road = _parse_road(road_elem)
        roads[road.id] = road
    junction_ids = [int(j.get("id")) for j in root.findall("junction")]
    header_elem = root.find("header")
    header = dict(header_elem.attrib) if header_elem is not None else {}
    return RoadNetwork(roads, junction_ids, header)


def load_opendrive(path) -> RoadNetwork:
    """从 .xodr 文件解析路网。"""
    return parse_opendrive(Path(path).read_text(encoding="utf-8"))
