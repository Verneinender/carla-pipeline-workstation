"""逻辑场景：用参数描述一类交通情形，再把一组具体参数写成 OpenSCENARIO 1.0 文件。

纯 Python（加 scenariogeneration 和标准库），不 import carla，可以不开仿真器做单元测试。

一、功能场景 → 逻辑场景 → 具体场景
    这是 PEGASUS 项目提出、后来被 ISO 34501/34502 采纳的三层场景描述：

    功能场景（functional）  用自然语言描述，给人看：
                            "自车跟着前车走，前车突然急刹。"
    逻辑场景（logical）     把功能场景里的可变因素列成参数，并给出每个参数的取值范围：
                            自车速度 5–14 m/s，初始车距 15–40 m，前车减速度 2–8 m/s² ……
                            本文件里的每个 LogicalScenario 子类就是一个逻辑场景。
    具体场景（concrete）    每个参数都取了一个确定的值，可以直接交给仿真器执行：
                            自车 8.33 m/s，车距 25 m，前车在 2 s 时以 4 m/s² 刹停 ……
                            一个具体场景 = 一个 .xosc 文件。

    从逻辑场景得到很多具体场景的过程叫"采样"（见 scenarios/sampling.py）。
    这样分层的好处：测试覆盖率可以按参数空间来衡量（"减速度 6–8 m/s² 这一段测过没有"），
    而不是数"写了多少个场景文件"。

二、OpenSCENARIO 的结构
    一个 .xosc 文件的主体是 Storyboard（故事板），像一出戏的剧本：

    Entities            演员表：每个 ScenarioObject 是一个参与者（车、行人），名字就是它的角色名。
    Storyboard
    ├── Init            开场：把每个演员放到起点（TeleportAction）、给初速度（SpeedAction）、
    │                   指定控制器（ControllerAction）。Init 里的动作在 t = 0 一次性执行。
    └── Story           故事（可以有多个，并行）
        └── Act         幕：有开始条件（StartTrigger）和结束条件（StopTrigger）
            └── ManeuverGroup   一组演员（Actors）要执行的机动
                └── Maneuver    一个机动（如"刹车"）
                    └── Event   事件：一个 StartTrigger + 若干 Action。
                        │       条件满足时，事件里的动作开始执行
                        └── Action  具体动作：改变速度、变道、指定控制器……

    触发条件（Trigger → ConditionGroup → Condition）分两大类：
      ByValueCondition    看全局量：仿真时间（SimulationTimeCondition）、
                          某个故事板元素的状态（StoryboardElementStateCondition，如"某事件结束了"）
      ByEntityCondition   看实体：两车距离（RelativeDistanceCondition）、到达某位置、碰撞……
    同一个 ConditionGroup 里的条件是"与"，多个 ConditionGroup 之间是"或"。
    conditionEdge="rising" 按标准表示条件从假变真的那一刻才触发（但 SR 忽略它，见第四节第 8 条）。

三、ISO 34502 的场景分类
    ISO 34502（自动驾驶系统基于场景的安全评估框架）把影响驾驶安全的因素归成三类扰动：
      感知扰动（perception disturbance）     传感器看不清：雨雾、夜间、逆光、遮挡……
      交通扰动（traffic disturbance）        其他交通参与者的行为：前车急刹、切入、行人横穿……
      车辆运动扰动（vehicle motion disturbance）自车自身的动力学受扰：路面湿滑、侧风、坡道……
    本文件的三个逻辑场景都属于交通扰动。感知扰动在我们的管线里由采集配置的天气叠加
    （同一个具体场景在晴天、大雨、夜雾下各采一次，轨迹完全相同，只有图像不同）。

四、为什么这样写 xosc：ScenarioRunner（SR，v0.9.16）的实测行为
    我们用 CARLA ScenarioRunner 执行这些文件。可行性实验确认了 SR 的几个特点，生成器必须迁就：
    1. SR 只读 OpenSCENARIO 1.0：生成时 osc_minor_version=0，只用 1.0 的枚举名（cartesianDistance）。
    2. SpeedActionDynamics 的 shape 被忽略；value 被当作"这个动作保持 RUNNING 的秒数"
       （dynamicsDimension="distance" 时是米）。减速度不由它控制，而由控制器
       simple_vehicle_control 的 max_deceleration 属性限制（实测设定 4.0 → 前车平均 4.27 m/s²）。
       控制器 Property 不能用 $参数，必须写字面值。
    3. 场景结束条件必须写在 Act 级的 StopTrigger 里，Storyboard 级的不生效。
       另外（本模块实测）：Act 在"所有事件都执行完"时也会结束。如果事件里的速度动作
       value=0，它在下一帧就算完成，Act 会早于 duration_s 结束。所以每个速度动作都写成
       step + time + value=duration_s：速度阶跃改变，动作一直 RUNNING 到 StopTrigger 为止。
    4. LanePosition 的 offset 符号与标准相反，一律写 0；路边位置用路肩车道的 LanePosition。
    5. 默认控制器是物理 PID，刹车末段有 15–27 m/s² 的突变，所以脚本化车辆统一用
       simple_vehicle_control（它直接设定速度，不经过 CARLA 的车辆动力学）。
    6. 参数化全部放在 Python 里，文件里写的是具体数值，不用 ParameterDeclaration。
    7. 自车实体名叫 hero（Property type=ego_vehicle），放在 Entities 第一个；
       下游按 Entities 的声明顺序分配稳定编号。
    8. （本模块实测/读码）SR 忽略 conditionEdge：条件是"电平触发"的，只要为真就触发，
       不是"从假变真的那一刻"。所以一开始就为真的条件会在第一帧触发——合理性检查里的
       trigger_at_start 就是防这个。
    9. （本模块实测/读码）SR 把 Condition 的 delay 放在条件判断之前：生成的是
       Sequence(TimeOut(delay), 条件)，即"先等 delay 秒再开始检查条件"，而标准的含义是
       "条件成立后再等 delay 秒"。事件激活得早（Act 一开始就激活），delay 早就过完了，等于没写。
       所以本模块不用 delay 表达反应时间，而是把反应时间换算进触发阈值
       （例如切入场景：切入车速度降到 cutter_speed − cutter_decel × ego_reaction_s 以下时自车才反应）。
   10. （本模块实测/读码）SR 的变道是"直线驶向 lane_change_distance 之外的侧方路点"：弯道上这条弦向弯内偏，
       写进文件的变道距离与实际横移路程不成稳定比例（同样写 25 m，越线点在触发后 10–22 m）。
       生成器把它当作名义值，预测用 sr_lane_change_path 按 SR 的机制几何地重建（见 CutIn）。

五、距离的约定
    所有距离都量到实体**中心**（CARLA 车辆的 location 就在车身中心附近）。要换算成车头到车尾的
    净距，减去两车半长之和（本模块按 CAR_LENGTH_M = 4.9 m 估算）。距离分两类：
    1. 位置/间距类（initial_gap_m、cutter_start_ahead_m、cut_in_gap_m、walker_ahead_m）：
       **沿自车车道中心线的弧长**，即自车真要开多少米。不在自车车道上的实体（相邻车道的切入车、
       路边的行人）取它在自车车道上的投影：同一个 s 处的自车车道中心点。
       OpenSCENARIO 的 LanePosition 用 s（沿参考线），弯道上 s 差 ≠ 车道上的弧长：
       道路 10 弧段外侧 -1 车道上 1 m 弧长只对应 0.958 m 的 s，-2 车道 0.883 m。
       生成器用路网把弧长精确换算成 s（逐段积分，跨越弧/直线分界也精确）；没有 .xodr 时用内置的
       Town10 道路几何（与 .xodr 逐字相同）。用了哪种写在旁注 .json 的 derived.geometry_source。
    2. 触发距离类（ego_brake_gap_m、trigger_distance_m、ego_brake_distance_m）：两个中心的
       **直线距离**——SR 的 RelativeDistanceCondition（cartesianDistance, freespace=false）就是
       这么算的，也是"看到对方有多远"的自然定义。行人场景里它包含横向分量。
    3. lane_change_distance_m 是写进 xosc 的名义值，SR 实际的变道路程与它不成稳定比例（见 CutIn）。
    一致性检查（conformance.py）用同样的定义量实测值：位置/间距类量沿自车实际轨迹的弧长。
"""
from __future__ import annotations

import datetime
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from scenariogeneration import xosc

from . import opendrive as odr

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------
OSC_MINOR_VERSION = 0          # SR 只读 OpenSCENARIO 1.0
MAP_NAME = "Town10HD_Opt"

# 生成文件里的 FileHeader 日期写死：scenariogeneration 默认用"现在"，那样同一组参数
# 每次生成的文件都不一样，没法比较、也没法检查确定性。
FIXED_CREATION_DATE = datetime.datetime(2026, 1, 1, 0, 0, 0)
AUTHOR = "carla-perception-pipeline"

# Town10HD_Opt 里够长的三条普通道路（10、1、5）的参考线几何，逐字抄自 CARLA 0.9.16 导出的 .xodr
# （scripts/04_export_opendrive.py）。每段：(s, x, y, hdg, length, 类型, 曲率)。
# 为什么内置：单元测试和没有 data/maps/*.xodr 的机器上也要能按真实弯道换算距离——
# 道路 10 的前 62.5 m 是半径 39.4 m 的弧，按直路算会让间距差 4%–13%、切入时刻差 1–2 s。
TOWN10_BUILTIN_GEOMETRY = {
    10: (120.40156041807725, (
        (0.0, 104.72999572753906, 22.68000030517578, 1.5560509823599684, 62.50630053159344, "arc", 0.02537264572569779),
        (62.50630053159344, 65.3056547280398, 62.67365085390342, -3.1411841058075023, 57.895259886483814, "line", 0.0),
    )),
    1: (119.92999999999999, (
        (0.0, 19.35999870300293, -135.70999145507812, -0.005592880726049465, 45.32061054238945, "line", 0.0),
        (45.32061054238945, 64.67990042575735, -135.96346290282418, -0.005592880726049465, 32.221759014301284, "arc", 0.027559963137838032),
        (77.54236955669074, 92.90499496459961, -122.72999572753906, 0.8824376099443945, 33.17404224845248, "arc", 0.020544342152362866),
        (110.71641180514322, 103.98770716792347, -92.1400309464869, 1.5639764844735438, 9.213588194856769, "line", 0.0),
    )),
    5: (106.75, (
        (0.0, -71.6595641634695, -134.02091574832465, 2.916918678975015, 31.722954945486258, "arc", -0.02378806701891168),
        (31.722954945486265, -97.18999862670898, -116.47999954223633, -4.120894406485714, 43.121576861071944, "arc", -0.013976847607685508),
        (74.8445318065582, -109.34073206727797, -75.78332608297428, 1.5595871923035711, 31.905468193441806, "line", 0.0),
    )),
}
# 三条路的车道布局相同（只有一个车道段，宽度为常数）：每侧 1、2 是 3.5 m 行车道，
# 3 是 2 m 路肩，4 是 0.635 m 路肩，5 是 6 m 人行道。
TOWN10_LANE_LAYOUT = ((1, "driving", 3.5), (2, "driving", 3.5), (3, "shoulder", 2.0),
                      (4, "shoulder", 0.635), (5, "sidewalk", 6.0))
TOWN10_ROAD_LENGTHS_M = {rid: g[0] for rid, g in TOWN10_BUILTIN_GEOMETRY.items()}
# 没有路网、也不是内置道路时，按直路和下面的典型布局粗查
DEFAULT_LANE_WIDTH_M = 3.5
DEFAULT_DRIVING_LANES_PER_SIDE = 2
# 路肩 ±3 的中心离参考线 |t| = 2 × 3.5 + 2 / 2 = 8.0 m（行人起点）
DEFAULT_CURB_T_M = 8.0

# 预测（第 4 节的一维运动学）用的车辆近似尺寸（米）。林肯 MKZ 2020 约 4.89 × 2.09 m，
# Tesla Model 3 约 4.79 × 2.16 m，取一个略大的整数值，偏保守。
CAR_LENGTH_M = 4.9
CAR_WIDTH_M = 2.1
WALKER_RADIUS_M = 0.35

# SR 的 ChangeActorLateralMotion + simple_vehicle_control 的变道过程（2000/2100 服务器实测，道路 10，
# 8 次运行：名义变道距离 L = 15–35 m，切入车 8.7–13.8 m/s；数据见报告）：
#   * 横向运动在变道动作开始后 d0 = 2.7–5.9 m（平均 4.0 m）才开始；
#   * 横向 10%→90% 的路程按线性外推到全程，是 L 的 0.71–1.39 倍（平均 1.16），随速度和 L 变化，
#     不是 L 的稳定函数：车速高时还会出现"先横移到越线、停住、等 SR 换路点后再横移"的两段式。
#     所以 lane_change_distance_m 保留为"写进 xosc 的名义值"，一致性表里这一行标注为 SR 实现偏差；
#   * 越过车道分界线后再走 9.2–9.9 m，变道动作才算结束（SR 代码里是 10 m），这个关系稳定。
# 预测里用平均值近似（只影响"预测"时刻，不影响写进文件的参数），剩余误差见报告。
SR_LANE_CHANGE_SAME_LANE_M = 6.0     # SR 在本车道上规划到 6 m（每 2 m 一个路点，直到 ≥ 5 m）
SR_WAYPOINT_REACHED_M = 4.0          # simple_vehicle_control 的 waypoint_reached_threshold 默认值
# 按 SR 的路点几何，触发后走到离 6 m 路点 4 m 处（约 2 m）就转向侧方路点；但车身朝向要靠角速度慢慢转过去，
# 实测横向位移达到 3% 时切入车已走了 4.3–5.4 m（8 次运行，平均 5.0 m，与名义距离和车速基本无关）。
# 这是对执行器的直接测量（不是按场景结果拟合的系数），用它作为横移的起点。
SR_LANE_CHANGE_START_M = 5.0
SR_LANE_CHANGE_SETTLE_M = 10.0       # 越过车道分界线后再走 10 m 动作才结束（parser 里 distance_other_lane=10）
# 用"速度降到阈值以下"做触发条件时，阈值至少要比巡航速度低这么多（米/秒）。
# 实测 simple_vehicle_control 下逐帧速度有 ±0.15 m/s 的锯齿（8.21/8.44 交替），留足余量免得误触发。
MIN_SPEED_TRIGGER_MARGIN_MPS = 0.5

EGO_BLUEPRINT = "vehicle.lincoln.mkz_2020"
OTHER_BLUEPRINT = "vehicle.tesla.model3"
WALKER_BLUEPRINT = "walker.pedestrian.0001"

# ISO 34502 的三类扰动
ISO_PERCEPTION = "perception_disturbance"
ISO_TRAFFIC = "traffic_disturbance"
ISO_VEHICLE_MOTION = "vehicle_motion_disturbance"

# 预测用的时间步长（秒），与采集的 20 fps 一致
PREDICT_DT_S = 0.05


# --------------------------------------------------------------------------
# 参数定义、选址、检查结果
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    """逻辑场景的一个参数。

    连续参数：取值范围 [low, high]，单位 unit。
    类别参数：choices 非空（例如行人从 "right" 还是 "left" 出发），low/high 不用。
    sampled=False 的参数不参与采样，总是取默认值（例如场景时长 duration_s）。
    """
    name: str
    unit: str
    low: float
    high: float
    default: object
    description: str
    choices: Optional[Tuple[str, ...]] = None
    sampled: bool = True

    @property
    def is_categorical(self) -> bool:
        return self.choices is not None

    def problem(self, value) -> Optional[str]:
        """value 不合法时返回原因，合法返回 None。"""
        if self.is_categorical:
            return None if value in self.choices else f"{self.name}={value!r} 不在 {self.choices} 里"
        try:
            v = float(value)
        except (TypeError, ValueError):
            return f"{self.name}={value!r} 不是数"
        if not math.isfinite(v):
            return f"{self.name}={value!r} 不是有限数"
        # 容许 1e-9 的数值误差（采样时四舍五入到 3 位小数，可能刚好落在端点外一点点）
        if v < self.low - 1e-9 or v > self.high + 1e-9:
            return f"{self.name}={v:g} {self.unit} 超出范围 [{self.low:g}, {self.high:g}]"
        return None


@dataclass(frozen=True)
class Site:
    """场景选址：在哪条路（road_id）、自车在哪条车道（lane_id）、自车起点 s（米）。

    车道编号按 OpenDRIVE：负编号顺 s 方向行驶，正编号逆 s 方向行驶（靠右行驶的地图）。
    所以 lane_id > 0 时自车沿 s 减小的方向开，其他实体的 s 也按这个方向推算。
    """
    road_id: int = 10
    lane_id: int = -1
    start_s_m: float = 10.0
    map_name: str = MAP_NAME

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Issue:
    """合理性检查发现的问题。

    level = "error"    这组参数在逻辑上不成立（开出道路、负间距、触发条件一开始就满足……），
                       生成的文件跑不出想要的情形。采样时一定丢弃。
    level = "warning"  能跑，但结果可能不是想要的（预测会相撞、场景时长内演不完）。
                       采样时 strict=True（默认）也丢弃。
    """
    level: str
    code: str
    message: str


@dataclass
class SiteGeometry:
    """把 Site 解析成预测和生成 xosc 需要的几何量。

    direction        自车行驶方向相对 s：+1 顺 s，-1 逆 s
    road_length_m    道路长度；None 表示不知道（没给路网、也不是内置的 Town10 道路）
    lane_t           {车道 id: 车道中心的 t（米，左正右负，在自车起点 s 处）}
    lane_type        {车道 id: 类型}
    driving_lanes    全程都是行车道的车道 id
    road             scenarios.opendrive.Road；没有时为 None，此时把道路当成直路
    geometry_source  几何从哪来："xodr"（给了路网）、"builtin_town10"（内置的 Town10 道路几何）、
                     "straight_assumption"（都没有，按直路粗算）。写进旁注 .json。

    弧长与 s：s 沿参考线量。车道中心线与参考线平行、相距 t，在曲率 κ 的弧上，车道上走 1 m，
    s 只变化 1 / (1 − κ·t) 米：弯道外侧车道比参考线长，内侧比参考线短。
    道路 10 的前 62.5 m 是半径 39.4 m 的左转弧：-1 车道（t = −1.75）系数 1.044，-2 车道 1.133。
    本模块的位置/间距类参数一律是"沿自车车道中心线的弧长"（真实米数），写进 xosc 之前用
    lane_arc / s_ahead 换算成 s；横跨车道的实体（相邻车道的切入车、路边的行人）取与自车车道上
    那一点相同的 s——它们在那一点的法线上，相当于"投影到自车车道上"再量弧长。
    """
    site: Site
    direction: int
    road_length_m: Optional[float]
    lane_t: Dict[int, float]
    lane_type: Dict[int, str]
    driving_lanes: List[int]
    road: object = None
    geometry_source: str = "straight_assumption"

    @property
    def t_ego(self) -> float:
        return self.lane_t[self.site.lane_id]

    def progress(self, s: float) -> float:
        """道路 s 相对自车起点、沿自车车道中心线的有符号弧长（米，沿自车行驶方向为正）。"""
        return self.direction * self.lane_arc(self.site.start_s_m, s, self.t_ego)

    def s_ahead(self, arc_m: float) -> float:
        """自车起点前方 arc_m 米（沿自车车道中心线的弧长，负值表示在后方）对应的道路 s。"""
        return self.s_from_arc(self.site.start_s_m, self.direction * arc_m, self.t_ego)

    def lateral_left_m(self, lane_id: int) -> float:
        """lane_id 车道中心相对自车车道中心的横向距离，以"自车行驶方向的左侧"为正。

        t 是相对 s 方向的左正；自车逆 s 行驶时左右对调，所以乘以 direction。
        """
        return self.direction * (self.lane_t[lane_id] - self.lane_t[self.site.lane_id])

    # ---- 曲率、弧长与平面坐标 ----------------------------------------------
    def _segments(self):
        """[(s 起点, s 终点, 曲率)]，覆盖整条路；没有路网时为空（当直路）。"""
        if self.road is None:
            return []
        geoms = self.road.geometries
        out = []
        for i, g in enumerate(geoms):
            end = geoms[i + 1].s if i + 1 < len(geoms) else self.road_length_m
            out.append((g.s, end, g.curvature if g.kind == "arc" else 0.0))
        return out

    def curvature(self, s: float) -> float:
        """参考线在 s 处的曲率（1/米，左转为正）；直路、道路两端之外、没有路网时为 0。"""
        for a, b, k in self._segments():
            if a - 1e-9 <= s < b:
                return k
        return 0.0

    def ds_per_lane_m(self, s: float, t: float) -> float:
        """在横向偏移 t 处沿车道走 1 m，s 增加多少米：1 / (1 − κ(s)·t)。"""
        return 1.0 / (1.0 - self.curvature(s) * t)

    def lane_arc(self, s0: float, s1: float, t: float) -> float:
        """横向偏移 t 的车道中心线上，从 s0 到 s1 的有符号弧长（米）：∫ (1 − κ(s)·t) ds。

        每段几何的曲率是常数，所以逐段精确求和（跨越弧/直线分界也精确）。
        道路两端之外当直线延长（κ = 0）。
        """
        lo, hi = min(s0, s1), max(s0, s1)
        total = hi - lo
        for a, b, k in self._segments():
            overlap = min(hi, b) - max(lo, a)
            if overlap > 0:
                total -= k * t * overlap
        return total if s1 >= s0 else -total

    def s_from_arc(self, s0: float, arc_m: float, t: float) -> float:
        """lane_arc 的反函数：从 s0 出发沿车道（t）走有符号弧长 arc_m 后的 s。

        lane_arc 对 s1 单调递增（1 − κt > 0），用二分法求解，精度 1e-9 m。
        """
        if arc_m == 0:
            return s0
        span = 2.0 * abs(arc_m) + 1.0
        lo, hi = (s0, s0 + span) if arc_m > 0 else (s0 - span, s0)
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if self.lane_arc(s0, mid, t) < arc_m:
                lo = mid
            else:
                hi = mid
            if hi - lo < 1e-10:
                break
        return 0.5 * (lo + hi)

    def xy(self, s: float, t: float) -> Tuple[float, float]:
        """道路坐标 (s, t) → 平面坐标（OpenDRIVE 坐标系，米）。超出道路两端时沿端点朝向直线外推。"""
        if self.road is None:
            return s, t
        s_c = min(max(s, 0.0), self.road_length_m)
        x, y, h = self.road.reference_point(s_c)
        extra = s - s_c
        x, y = x + extra * math.cos(h), y + extra * math.sin(h)
        return x - t * math.sin(h), y + t * math.cos(h)

    def st_from_xy(self, x: float, y: float, s_guess: float) -> Tuple[float, float]:
        """平面坐标 → 道路坐标 (s, t)：xy 的反函数，从 s_guess 出发做几次牛顿迭代。

        每次把点到参考线点的向量投影到切线上修正 s（弯道上收敛很快，离参考线 10 m 内 5 次足够），
        最后投影到左法线上得 t。
        """
        if self.road is None:
            return x, y
        s = s_guess
        for _ in range(8):
            xr, yr = self.xy(s, 0.0)
            h = self._heading(s)
            ds = (x - xr) * math.cos(h) + (y - yr) * math.sin(h)
            # 离参考线 t 处，沿切线 1 m 对应参考线上 1/(1 − κt) m
            t_now = -(x - xr) * math.sin(h) + (y - yr) * math.cos(h)
            s += ds / max(1.0 - self.curvature(s) * t_now, 0.2)
            if abs(ds) < 1e-6:
                break
        xr, yr = self.xy(s, 0.0)
        h = self._heading(s)
        return s, -(x - xr) * math.sin(h) + (y - yr) * math.cos(h)

    def _heading(self, s: float) -> float:
        if self.road is None:
            return 0.0
        return self.road.reference_point(min(max(s, 0.0), self.road_length_m))[2]

    def distance(self, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """两个 (s, t) 点的平面直线距离（米），即 SR 的 cartesianDistance。"""
        (xa, ya), (xb, yb) = self.xy(*a), self.xy(*b)
        return math.hypot(xa - xb, ya - yb)

    # ---- 车道 ------------------------------------------------------------
    def adjacent_same_direction_lane(self) -> Optional[int]:
        """与自车同向的相邻行车道：优先外侧（右侧，|id| 更大），没有则内侧。"""
        lane = self.site.lane_id
        sign = 1 if lane > 0 else -1
        for cand in (sign * (abs(lane) + 1), sign * (abs(lane) - 1)):
            if cand != 0 and cand in self.driving_lanes:
                return cand
        return None

    def curb_lane(self, side: str) -> Optional[int]:
        """自车行驶方向右侧（side="right"）或左侧（"left"）紧挨着行车道外面的那条非行车道。

        靠右行驶时，自车行驶方向的右侧就是与自车车道同号的一侧。
        """
        ego_sign = 1 if self.site.lane_id > 0 else -1
        sign = ego_sign if side == "right" else -ego_sign
        same_side = [abs(l) for l in self.driving_lanes if (l > 0) == (sign > 0)]
        if not same_side:
            return None
        cand = sign * (max(same_side) + 1)
        return cand if cand in self.lane_t else None


def sr_lane_change_path(geom: SiteGeometry, s_trigger: float, t_from: float, t_to: float,
                        lane_change_distance_m: float, step_m: float = 0.1, settle_m: float = 40.0):
    """按 SR 的执行机制，几何地重建变道轨迹。返回 [(从触发起走过的路程 m, s, t)]。

    不拟合任何系数，只用 SR 代码里的常数（srunner/tools/scenario_helper.py 的
    generate_target_waypoint_list_multilane、simple_vehicle_control）：
      1. 触发时，SR 规划路点：本车道每 2 m 一个，直到累计 ≥ 5 m（即 2、4、6 m 处），然后是
         "6 m 处的路点沿本车道再走 lane_change_distance" 那一点的相邻车道路点（侧方路点），
         之后是目标车道上每 2 m 一个。
      2. simple_vehicle_control 把速度方向直接设成"指向当前路点"，离路点 < 4 m 就换下一个。
         所以触发后走到离 6 m 路点 4 m 处（约 2 m）就转向侧方路点，沿一条**直线弦**驶去；
         车身朝向跟上需要时间，实测横移在触发后约 SR_LANE_CHANGE_START_M = 5 m 才开始，这里从那里起画弦。
         弯道上这条弦向弯内偏（偏量约 L² / 2R，L = 25 m、R = 44 m 时约 7 m），所以在左转弧上向左切入时
         越线比直路早得多——这就是实测"变道距离 / 名义值"在 0.7–1.4 倍之间变化的主要原因。
      3. 离侧方路点 < 4 m 后，沿目标车道的路点走：这里用 4 m 前视距离的纯跟踪近似。
    没有建模的：车身朝向通过角速度慢慢跟上，实际轨迹比直线弦更平缓。实测越线点比本模型晚 1–7 m
    （名义距离越长越晚），所以预测的越线、切入车制动、自车制动时刻偏早 0.1–0.7 s。
    试过另一个极端"车完全沿车身朝向走、朝向按 SR 的角速度公式追路点"（纯跟踪曲线），又晚了 4–20 m；
    真实车辆介于两者之间，要再精确就得拟合一个混合系数，这里不做。
    """
    dirn = geom.direction
    out = [(0.0, s_trigger, t_from)]
    d, s, t = 0.0, s_trigger, t_from
    # 阶段 1：本车道上走到开始转向
    while d < SR_LANE_CHANGE_START_M:
        d += step_m
        s += dirn * step_m * geom.ds_per_lane_m(s, t)
        out.append((d, s, t))
    # 阶段 2：沿直线弦驶向侧方路点
    s_side = geom.s_from_arc(s_trigger, dirn * (SR_LANE_CHANGE_SAME_LANE_M + lane_change_distance_m), t_from)
    tx, ty = geom.xy(s_side, t_to)
    x, y = geom.xy(s, t)
    while math.hypot(tx - x, ty - y) >= SR_WAYPOINT_REACHED_M:
        L = math.hypot(tx - x, ty - y)
        x += (tx - x) / L * step_m
        y += (ty - y) / L * step_m
        d += step_m
        s, t = geom.st_from_xy(x, y, s)
        out.append((d, s, t))
    # 阶段 3：沿目标车道（4 m 前视的纯跟踪）
    d_end = d + settle_m
    while d < d_end:
        s_aim = s + dirn * SR_WAYPOINT_REACHED_M * geom.ds_per_lane_m(s, t_to)
        ax, ay = geom.xy(s_aim, t_to)
        L = math.hypot(ax - x, ay - y)
        x += (ax - x) / L * step_m
        y += (ay - y) / L * step_m
        d += step_m
        s, t = geom.st_from_xy(x, y, s)
        out.append((d, s, t))
    return out


class _Body:
    """预测里的一个实体：道路坐标 (s, t)、速度 v（米/秒，沿车道）、目标速度、减速度上限。"""

    def __init__(self, geom: SiteGeometry, s: float, t: float, v: float, decel: float = math.inf):
        self.geom, self.s, self.t, self.v, self.target, self.decel = geom, s, t, v, v, decel
        self.travel_m = 0.0   # 沿自身路径累计行驶距离

    @property
    def st(self) -> Tuple[float, float]:
        return self.s, self.t

    def step(self, dt: float):
        self.v = _approach(self.v, self.target, self.decel, None, dt)
        d = self.v * dt
        self.s += self.geom.direction * d * self.geom.ds_per_lane_m(self.s, self.t)
        self.travel_m += d


def builtin_town10_road(road_id: int) -> Optional["odr.Road"]:
    """用内置的几何和车道布局构造 Town10HD_Opt 的道路 10/1/5（scenarios.opendrive.Road）。"""
    if road_id not in TOWN10_BUILTIN_GEOMETRY:
        return None
    length, geoms = TOWN10_BUILTIN_GEOMETRY[road_id]
    lanes = {0: odr.Lane(0, "none", [])}
    for k, kind, width in TOWN10_LANE_LAYOUT:
        for sign in (1, -1):
            lanes[sign * k] = odr.Lane(sign * k, kind, [odr.Poly3(0.0, width, 0.0, 0.0, 0.0)])
    return odr.Road(id=road_id, name=f"Road {road_id}", length=length, junction=-1,
                    geometries=[odr.Geometry(*g) for g in geoms],
                    lane_sections=[odr.LaneSection(0.0, lanes)])


def resolve_site(site: Site, network=None) -> Tuple[Optional[SiteGeometry], List[Issue]]:
    """检查选址并解析几何。network 是 scenarios.opendrive.RoadNetwork（可选）。

    几何来源的优先级：给了路网用路网（xodr）；否则 Town10HD_Opt 的道路 10/1/5 用内置几何
    （builtin_town10，与 .xodr 逐字相同）；都不是就按直路和典型车道布局粗算（straight_assumption）。
    有道路对象时检查：道路存在、不在路口内、起点在路上、车道全程是行车道。
    """
    issues: List[Issue] = []
    if site.lane_id == 0:
        return None, [Issue("error", "bad_lane", "车道 0 是参考线，不能放车")]
    road, source = None, "straight_assumption"
    if network is not None:
        road = network.roads.get(site.road_id)
        if road is None:
            return None, [Issue("error", "no_road", f"路网里没有道路 {site.road_id}")]
        source = "xodr"
    elif site.map_name == MAP_NAME:
        road = builtin_town10_road(site.road_id)
        source = "builtin_town10" if road is not None else source

    if road is not None:
        if road.in_junction:
            issues.append(Issue("error", "junction_road",
                                f"道路 {site.road_id} 在路口 {road.junction} 内，路口内的连接道路很短且互相重叠"))
        if not (0.0 <= site.start_s_m <= road.length):
            return None, issues + [Issue("error", "s_out_of_road",
                                         f"起点 s={site.start_s_m} m 不在道路 {site.road_id}（长 {road.length:.1f} m）上")]
        driving = road.driving_lane_ids()
        if site.lane_id not in driving:
            issues.append(Issue("error", "not_driving_lane",
                                f"车道 {site.lane_id} 不是道路 {site.road_id} 的全程行车道（全程行车道：{driving}）"))
            return None, issues
        section = road.lane_section_at(site.start_s_m)
        lane_t = {lid: road.lane_center_t(lid, site.start_s_m) for lid in section.lanes if lid != 0}
        lane_type = {lid: lane.type for lid, lane in section.lanes.items() if lid != 0}
        return SiteGeometry(site, road.driving_direction(site.lane_id), road.length, lane_t, lane_type,
                            driving, road, source), issues

    # 没有道路几何：按直路和 Town10 的典型车道布局粗查
    issues.append(Issue("warning", "unchecked_site",
                        f"没有路网，也不是内置道路，不知道道路 {site.road_id} 的长度、弯道和车道，按直路粗查"))
    n = DEFAULT_DRIVING_LANES_PER_SIDE
    if abs(site.lane_id) > n:
        return None, issues + [Issue("error", "not_driving_lane",
                                     f"典型布局每侧只有 {n} 条行车道，车道 {site.lane_id} 不是行车道")]
    lane_t: Dict[int, float] = {}
    lane_type: Dict[int, str] = {}
    for sign in (1, -1):
        for k in range(1, n + 1):
            lane_t[sign * k] = sign * (k - 0.5) * DEFAULT_LANE_WIDTH_M
            lane_type[sign * k] = "driving"
        lane_t[sign * (n + 1)] = sign * DEFAULT_CURB_T_M
        lane_type[sign * (n + 1)] = "shoulder"
    driving = [l for l in lane_t if lane_type[l] == "driving"]
    direction = 1 if site.lane_id < 0 else -1
    return SiteGeometry(site, direction, None, lane_t, lane_type, driving, None, source), issues


def _check_s_on_road(geom: SiteGeometry, name: str, s_values: Sequence[float],
                     margin_m: float = CAR_LENGTH_M / 2) -> List[Issue]:
    """检查实体在整个场景里的 s 都在道路上（离两端至少 margin_m，默认半个车长）。

    为什么要求不出道路：s 坐标只在一条路上有定义；路网读取、选址检查都只针对这一条路。
    开进下一条路在 CARLA 里未必出错，但就脱离了我们检查过的范围（比如进了路口）。
    """
    if geom.road_length_m is None:
        return []
    lo, hi = min(s_values), max(s_values)
    if lo < margin_m - 1e-9 or hi > geom.road_length_m - margin_m + 1e-9:
        return [Issue("error", "off_road",
                      f"{name} 的 s 范围 [{lo:.1f}, {hi:.1f}] m 超出道路 {geom.site.road_id} "
                      f"的可用范围 [{margin_m:.1f}, {geom.road_length_m - margin_m:.1f}] m")]
    return []


# --------------------------------------------------------------------------
# 预测：与 SR 执行逻辑一致的一维运动学
# --------------------------------------------------------------------------
@dataclass
class Prediction:
    """按场景的触发逻辑做的运动学预测（每 PREDICT_DT_S 秒一步）。

    坐标：progress 是沿自车车道中心线、从自车起点量起的弧长（米，自车行驶方向为正），
         其他实体取它所在 s 在自车车道上的投影；lateral 是相对自车车道中心的横向位置
         （米，自车行驶方向左侧为正）；s 是道路 s（用于"开出道路"的检查）。
    用途：合理性检查（会不会开出道路、会不会相撞、场景时长内演不演得完），
          以及给一致性检查提供"按设计应该在什么时候发生什么"的参照。
    这是理想模型（控制器瞬时响应、严格按 max_deceleration 减速），与仿真会有小偏差。
    """
    t_s: List[float] = field(default_factory=list)
    progress_m: Dict[str, List[float]] = field(default_factory=dict)
    lateral_m: Dict[str, List[float]] = field(default_factory=dict)
    speed_mps: Dict[str, List[float]] = field(default_factory=dict)
    s_m: Dict[str, List[float]] = field(default_factory=dict)
    events: Dict[str, Optional[float]] = field(default_factory=dict)   # 事件名 → 时刻（秒）或量（带 _m 后缀）
    min_center_gap_m: float = math.inf     # 全程最小中心直线距离（与另一个实体）
    collision: bool = False                # 按近似框是否有重叠

    def record(self, t: float, geom: SiteGeometry, bodies: Dict[str, Tuple[float, float, float]]):
        """bodies: 名字 → (s, t, v)。"""
        self.t_s.append(t)
        for name, (s, tt, v) in bodies.items():
            self.progress_m.setdefault(name, []).append(geom.progress(s))
            self.lateral_m.setdefault(name, []).append(geom.direction * (tt - geom.t_ego))
            self.speed_mps.setdefault(name, []).append(v)
            self.s_m.setdefault(name, []).append(s)

    def progress_range(self, name: str) -> Tuple[float, float]:
        values = self.progress_m[name]
        return min(values), max(values)


def _approach(v: float, target: float, decel: float, accel: Optional[float], dt: float) -> float:
    """速度向目标靠近一步：减速受 decel（m/s²）限制；加速不限（accel=None），
    与 simple_vehicle_control 不设 max_acceleration 时一致（目标速度一步到位）。"""
    if target < v:
        return max(target, v - decel * dt)
    if accel is None:
        return target
    return min(target, v + accel * dt)


def _boxes_overlap(dx: float, dy: float, len_a: float, wid_a: float, len_b: float, wid_b: float) -> bool:
    """两个轴对齐（都沿道路方向）的矩形是否重叠：中心差 (dx, dy)。"""
    return abs(dx) < (len_a + len_b) / 2 and abs(dy) < (wid_a + wid_b) / 2


# --------------------------------------------------------------------------
# 生成 xosc 的小积木
# --------------------------------------------------------------------------
def _fmt(x: float) -> float:
    """写进文件的数值统一保留 4 位小数：既足够精确（0.1 mm、0.1 ms），文件也好读。"""
    return round(float(x), 4)


def _vehicle(blueprint: str, kind: str) -> xosc.Vehicle:
    """车辆实体。name 是 CARLA 蓝图名；Property type 告诉 SR 它是自车还是普通参与者。

    BoundingBox/Axles 是 OpenSCENARIO 的必填项，SR 并不用它（实际尺寸来自 CARLA 蓝图），
    这里填一辆普通轿车的近似值。
    """
    bb = xosc.BoundingBox(CAR_WIDTH_M, CAR_LENGTH_M, 1.5, 1.4, 0.0, 0.75)
    front = xosc.Axle(0.5, 0.65, 1.6, 2.9, 0.33)
    rear = xosc.Axle(0.0, 0.65, 1.6, 0.0, 0.33)
    v = xosc.Vehicle(blueprint, xosc.VehicleCategory.car, bb, front, rear, 69.444, 10, 10)
    v.add_property("type", kind)
    return v


def _pedestrian(blueprint: str) -> xosc.Pedestrian:
    bb = xosc.BoundingBox(0.5, 0.5, 1.8, 0.0, 0.0, 0.9)
    p = xosc.Pedestrian(blueprint, 80.0, xosc.PedestrianCategory.pedestrian, bb, model=blueprint)
    p.add_property("type", "simulation")
    return p


def _simple_controller(max_deceleration_mps2: float) -> xosc.ControllerAction:
    """给车辆指定 SR 的 simple_vehicle_control 控制器。

    为什么：默认控制器是物理 PID，刹车末段减速度会突变到 15–27 m/s²；simple_vehicle_control
    直接设定速度，max_deceleration 限制每一步速度最多减少多少，减速度因此可控。
    Property 必须写字面值（SR 不解析控制器属性里的 $参数）。
    OpenSCENARIO 1.0 的 ControllerAction 要求 Assign 和 OverrideControllerValueAction 同时出现，
    后者全部 active=false（不覆盖任何踏板/方向盘）。
    """
    props = xosc.Properties()
    props.add_property("module", "simple_vehicle_control")
    props.add_property("max_deceleration", f"{_fmt(max_deceleration_mps2)}")
    override = xosc.OverrideControllerValueAction()
    for what in ("throttle", "brake", "clutch", "parkingbrake", "steeringwheel", "gear"):
        getattr(override, "set_" + what)(False, 0)
    return xosc.ControllerAction(xosc.AssignControllerAction(xosc.Controller("SimpleVehicleControl", props)),
                                 override)


def _lane_position(road_id: int, lane_id: int, s: float, heading_rel_rad: Optional[float] = None):
    """LanePosition，offset 一律写 0（SR 的 offset 符号与标准相反，见模块说明第四节）。

    heading_rel_rad：相对车道方向的朝向（弧度，逆时针为正，即正值朝左转）。
    """
    if heading_rel_rad is None:
        return xosc.LanePosition(_fmt(s), 0, lane_id, road_id)
    return xosc.LanePosition(_fmt(s), 0, lane_id, road_id,
                             xosc.Orientation(h=_fmt(heading_rel_rad), p=0, r=0,
                                              reference=xosc.ReferenceContext.relative))


def _speed_action(speed_mps: float, hold_s: float) -> xosc.AbsoluteSpeedAction:
    """把速度阶跃改为 speed_mps，并让这个动作保持 RUNNING hold_s 秒。

    SR 忽略 dynamicsShape，把 value 当作动作的持续时间（见模块说明第四节第 2、3 条）。
    写 hold_s = duration_s，动作就不会早于 Act 的 StopTrigger 结束，Act 也就不会提前收场。
    实际减速度由控制器的 max_deceleration 决定。
    """
    dyn = xosc.TransitionDynamics(xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, _fmt(hold_s))
    return xosc.AbsoluteSpeedAction(_fmt(speed_mps), dyn)


def _time_trigger(name: str, t_s: float, stop: bool = False) -> xosc.ValueTrigger:
    """仿真时间超过 t_s 秒时触发。"""
    return xosc.ValueTrigger(name, 0, xosc.ConditionEdge.rising,
                             xosc.SimulationTimeCondition(_fmt(t_s), xosc.Rule.greaterThan),
                             triggeringpoint="stop" if stop else "start")


def _distance_trigger(name: str, triggering: str, reference: str, value_m: float, rule,
                      distance_type=None) -> xosc.EntityTrigger:
    """triggering 实体与 reference 实体的距离满足 rule（lessThan / greaterThan）value_m 时触发。

    distance_type 默认 cartesianDistance（1.0 的枚举名；1.1 起改名 euclidianDistance）：
    两个 actor 中心的直线距离。longitudinal 在 SR 里是 |两者所在路点的 s 之差|（取绝对值！）。
    """
    if distance_type is None:
        distance_type = xosc.RelativeDistanceType.cartesianDistance
    cond = xosc.RelativeDistanceCondition(_fmt(value_m), rule, distance_type, reference,
                                          alongroute=False, freespace=False)
    return xosc.EntityTrigger(name, 0, xosc.ConditionEdge.rising, cond, triggering)


def _event(name: str, action_name: str, action, trigger) -> xosc.Event:
    ev = xosc.Event(name, xosc.Priority.overwrite)
    ev.add_action(action_name, action)
    ev.add_trigger(trigger)
    return ev


def _maneuver_group(name: str, actor: str, events: Sequence[xosc.Event]) -> xosc.ManeuverGroup:
    man = xosc.Maneuver(name.replace("ManeuverGroup", "Maneuver"))
    for ev in events:
        man.add_event(ev)
    mg = xosc.ManeuverGroup(name)
    mg.add_actor(actor)
    mg.add_maneuver(man)
    return mg


def _assemble(scenario_name: str, description: str, entities: xosc.Entities, init: xosc.Init,
              groups: Sequence[xosc.ManeuverGroup], duration_s: float, map_name: str) -> xosc.Scenario:
    """把实体、Init、机动组拼成完整的 Scenario。

    结束条件写在 Act 的 StopTrigger（SR 只认 Act 级的）；Storyboard 不写 StopTrigger。
    Act 的 StartTrigger 是"仿真时间 > 0"：第一帧就开始。
    """
    act = xosc.Act(f"{scenario_name}_act",
                   _time_trigger("ActStart", 0.0),
                   _time_trigger("ScenarioDuration", duration_s, stop=True))
    for g in groups:
        act.add_maneuver_group(g)
    story = xosc.Story(f"{scenario_name}_story")
    story.add_act(act)
    storyboard = xosc.StoryBoard(init)
    storyboard.add_story(story)
    road = xosc.RoadNetwork(roadfile=map_name, scenegraph="")
    return xosc.Scenario(description, AUTHOR, xosc.ParameterDeclarations(), entities, storyboard, road,
                         xosc.Catalog(), osc_minor_version=OSC_MINOR_VERSION,
                         creation_date=FIXED_CREATION_DATE)


# 给生成的 XML 加中文注释：只加在大的段落前面，帮助读文件的人对上模块说明第二节的结构。
_SECTION_COMMENTS = {
    "FileHeader": " 文件头：revMajor=1 revMinor=0 表示 OpenSCENARIO 1.0（ScenarioRunner 只支持 1.0） ",
    "ParameterDeclarations": " 参数声明：空。参数在 Python 里代入，文件里写的都是具体数值 ",
    "RoadNetwork": " 路网：LogicFile 是 CARLA 地图名，SR 据此确认/加载地图 ",
    "Entities": " 演员表：hero 是自车（必须第一个），其余实体名就是它在场景里的角色名 ",
    "Init": " 开场（t=0 一次性执行）：指定控制器、放到起点（LanePosition, offset=0）、给初速度 ",
    "Story": " 故事：Act（幕）里的每个 ManeuverGroup 是一个演员的机动；Event 在 StartTrigger 满足时执行 Action ",
}


def scenario_to_xml(scenario: xosc.Scenario, header_comment: str = "") -> str:
    """把 Scenario 转成带注释的 XML 文本（utf-8）。

    不用 scenariogeneration 的 write_xml：它不能加注释。这里在各大段前插入 XML 注释，
    文件头再加一段参数说明。注释里不能出现 "--"（XML 规定），这里统一替换掉。
    """
    root = scenario.get_element()

    def insert_comments(parent: ET.Element):
        children = list(parent)
        for i in reversed(range(len(children))):
            text = _SECTION_COMMENTS.get(children[i].tag)
            if text:
                parent.insert(i, ET.Comment(text))
            if children[i].tag == "Storyboard":
                insert_comments(children[i])

    insert_comments(root)
    ET.indent(root, space="  ")
    body = ET.tostring(root, encoding="unicode")
    head = '<?xml version="1.0" encoding="utf-8"?>\n'
    if header_comment:
        safe = header_comment.replace("--", "－－")
        head += f"<!--\n{safe}\n-->\n"
    return head + body + "\n"


# --------------------------------------------------------------------------
# 逻辑场景基类
# --------------------------------------------------------------------------
class LogicalScenario:
    """逻辑场景：名字、描述、ISO 34502 类别、参数定义，以及
    check（合理性检查）、predict（一维运动学预测）、build（生成 Scenario）。"""

    name: str = ""
    title: str = ""
    description: str = ""
    iso34502_category: str = ISO_TRAFFIC
    iso34502_label: str = ""
    params: Tuple[ParamSpec, ...] = ()
    default_site: Site = Site()
    # 场景里除自车外的实体名（按 Entities 里的声明顺序）
    roles: Tuple[str, ...] = ()

    # ---- 参数 ---------------------------------------------------------
    def spec(self, name: str) -> ParamSpec:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"{self.name} 没有参数 {name}")

    @property
    def sampled_params(self) -> Tuple[ParamSpec, ...]:
        return tuple(p for p in self.params if p.sampled)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def complete(self, params: Optional[dict] = None) -> dict:
        """用默认值补全参数；出现未定义的参数名时报错（多半是拼写错误）。"""
        params = dict(params or {})
        unknown = set(params) - {p.name for p in self.params}
        if unknown:
            raise KeyError(f"{self.name} 没有这些参数：{sorted(unknown)}")
        out = self.defaults()
        out.update(params)
        return out

    # ---- 检查 ---------------------------------------------------------
    def check(self, params: Optional[dict] = None, site: Optional[Site] = None,
              network=None) -> List[Issue]:
        """合理性检查：参数范围 → 选址 → 场景特有的逻辑 → 按预测检查行程与碰撞。"""
        p = self.complete(params)
        site = site or self.default_site
        issues = [Issue("error", "out_of_range", msg)
                  for spec in self.params if (msg := spec.problem(p[spec.name]))]
        if issues:
            return issues
        geom, site_issues = resolve_site(site, network)
        issues += site_issues
        if geom is None:
            return issues
        issues += self._check_logic(p, geom)
        if any(i.level == "error" for i in issues):
            return issues
        pred = self._predict(p, geom)
        issues += self._check_prediction(p, geom, pred)
        return issues

    def is_valid(self, params=None, site=None, network=None, strict: bool = True) -> bool:
        levels = {i.level for i in self.check(params, site, network)}
        return "error" not in levels and not (strict and "warning" in levels)

    def predict(self, params: Optional[dict] = None, site: Optional[Site] = None, network=None) -> Prediction:
        p = self.complete(params)
        geom, issues = resolve_site(site or self.default_site, network)
        if geom is None:
            raise ValueError("; ".join(i.message for i in issues))
        return self._predict(p, geom)

    # ---- 生成 ---------------------------------------------------------
    def build(self, params: Optional[dict] = None, site: Optional[Site] = None, network=None) -> xosc.Scenario:
        p = self.complete(params)
        geom, issues = resolve_site(site or self.default_site, network)
        if geom is None:
            raise ValueError("; ".join(i.message for i in issues))
        return self._build(p, geom)

    def to_xml(self, params: Optional[dict] = None, site: Optional[Site] = None, network=None) -> str:
        p = self.complete(params)
        site = site or self.default_site
        return scenario_to_xml(self.build(p, site, network), self.header_comment(p, site, network))

    def write(self, path, params: Optional[dict] = None, site: Optional[Site] = None, network=None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_xml(params, site, network), encoding="utf-8")
        return path

    def header_comment(self, p: dict, site: Site, network=None) -> str:
        """文件头注释：逻辑场景名、描述、选址和全部参数。"""
        lines = [f"  逻辑场景 {self.name}（{self.title}），ISO 34502：{self.iso34502_label}",
                 f"  {self.description}",
                 f"  选址：{site.map_name} 道路 {site.road_id}，自车车道 {site.lane_id}，起点 s = {site.start_s_m} m",
                 "  参数："]
        for spec in self.params:
            unit = f" {spec.unit}" if spec.unit else ""
            lines.append(f"    {spec.name:<24} = {p[spec.name]}{unit}    {spec.description}")
        try:
            derived = self.derived(p, site, network)
        except ValueError:
            derived = {}
        if derived:
            lines.append("  由参数换算、实际写进本文件的数值（几何来源 " + str(derived.pop("geometry_source")) + "）：")
            for k, v in derived.items():
                lines.append(f"    {k:<24} = {v}")
        lines.append("  位置/间距类参数是沿自车车道中心线的弧长，触发距离是中心直线距离（见 scenarios/logical.py 第五节）。")
        lines.append("  由 scripts/04_generate_scenarios.py 生成，参数已代入为具体数值。")
        return "\n".join(lines)

    def derived(self, params: Optional[dict] = None, site: Optional[Site] = None, network=None) -> dict:
        """由参数推出、实际写进 xosc 的数值（各实体的 s、换算后的触发阈值等），以及几何来源。

        写进旁注 .json，读文件的人能对上"参数 → 文件里的数"。
        """
        p = self.complete(params)
        geom, issues = resolve_site(site or self.default_site, network)
        if geom is None:
            raise ValueError("; ".join(i.message for i in issues))
        out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.xosc_values(p, geom).items()}
        out["geometry_source"] = geom.geometry_source
        return out

    # ---- 子类实现 -------------------------------------------------------
    def xosc_values(self, p: dict, geom: SiteGeometry) -> dict:
        return {}

    def _check_logic(self, p: dict, geom: SiteGeometry) -> List[Issue]:
        return []

    def _predict(self, p: dict, geom: SiteGeometry) -> Prediction:
        raise NotImplementedError

    def _check_prediction(self, p: dict, geom: SiteGeometry, pred: Prediction) -> List[Issue]:
        return []

    def _build(self, p: dict, geom: SiteGeometry) -> xosc.Scenario:
        raise NotImplementedError

    def _osc_name(self) -> str:
        return "".join(part.capitalize() for part in self.name.split("_"))


DURATION_SPEC = ParamSpec("duration_s", "s", 5.0, 20.0, 10.0,
                          "场景时长：仿真时间超过它时 Act 的 StopTrigger 结束场景", sampled=False)


# --------------------------------------------------------------------------
# 1. 前车急刹
# --------------------------------------------------------------------------
def _lon_lat(geom: SiteGeometry, a: _Body, b: _Body) -> Tuple[float, float]:
    """b 相对 a 的（纵向, 横向）中心距（米）：纵向是两者的 s 在自车车道中心线上的弧长差，
    横向是 t 差；都以自车行驶方向为正（横向左正）。用于近似框的重叠判断。"""
    lon = geom.direction * geom.lane_arc(a.s, b.s, geom.t_ego)
    lat = geom.direction * (b.t - a.t)
    return lon, lat


def _record(pred: Prediction, t: float, geom: SiteGeometry, bodies: Dict[str, _Body], extra=None):
    state = {k: (b.s, b.t, b.v) for k, b in bodies.items()}
    state.update(extra or {})
    pred.record(t, geom, state)


class LeadBrake(LogicalScenario):
    """前车急刹（lead vehicle braking）。

    功能场景：自车与前车在同一车道同速行驶；前车在 brake_time_s 时以 lead_decel_mps2 刹到停；
    自车在与前车的中心距小于 ego_brake_gap_m 时以 ego_decel_mps2 刹到停。

    距离的定义：
      initial_gap_m     沿自车车道中心线的弧长（两车中心之间，真实米数）。生成时用路网换算成 s。
      ego_brake_gap_m   两车中心的直线距离——SR 的 cartesianDistance 就是这么算的，
                        也是"看到前车有多远"的自然定义。同一车道上 18 m 处弧长与直线只差约 0.8%。

    触发设计：前车用仿真时间触发（SimulationTimeCondition），可重复、与自车无关；
    自车用距离触发（RelativeDistanceCondition），模拟"看到车距变小才反应"。
    ego_brake_gap_m 本身就包含了反应时间：想表达"距离 D 时看到、τ 秒后踩刹车"，
    就把阈值写成 D − 相对速度 × τ（SR 的 Condition delay 不能用，见模块说明第四节第 9 条）。
    """
    name = "lead_brake"
    title = "前车急刹"
    description = ("自车与前车同车道同速行驶，前车在给定时刻以给定减速度刹停；"
                   "自车在两车中心距小于阈值时制动到停止。")
    iso34502_label = "交通扰动 / 本车道前车减速"
    roles = ("lead",)
    default_site = Site(road_id=10, lane_id=-1, start_s_m=10.0)
    params = (
        ParamSpec("ego_speed_mps", "m/s", 5.0, 14.0, 8.33, "自车与前车的初速度（8.33 m/s ≈ 30 km/h）"),
        ParamSpec("initial_gap_m", "m", 15.0, 40.0, 25.0, "初始中心距，沿自车车道中心线的弧长"),
        ParamSpec("brake_time_s", "s", 1.0, 4.0, 2.0, "前车开始制动的仿真时间"),
        ParamSpec("lead_decel_mps2", "m/s^2", 2.0, 8.0, 4.0, "前车减速度（控制器 max_deceleration）"),
        ParamSpec("ego_brake_gap_m", "m", 10.0, 30.0, 18.0, "两车中心直线距离小于它时自车开始制动"),
        ParamSpec("ego_decel_mps2", "m/s^2", 3.0, 8.0, 5.0, "自车减速度（控制器 max_deceleration）"),
        DURATION_SPEC,
    )

    def xosc_values(self, p, geom):
        return {"ego_s_m": geom.s_ahead(0.0), "lead_s_m": geom.s_ahead(p["initial_gap_m"])}

    def _check_logic(self, p, geom):
        issues = []
        if p["initial_gap_m"] <= CAR_LENGTH_M:
            issues.append(Issue("error", "overlap_at_start",
                                f"初始中心距 {p['initial_gap_m']} m 不大于车长 {CAR_LENGTH_M} m，两车一开始就重叠"))
        xv = self.xosc_values(p, geom)
        d0 = geom.distance((xv["ego_s_m"], geom.t_ego), (xv["lead_s_m"], geom.t_ego))
        if p["ego_brake_gap_m"] >= d0:
            issues.append(Issue("error", "trigger_at_start",
                                f"自车制动阈值 {p['ego_brake_gap_m']} m ≥ 初始直线距离 {d0:.1f} m："
                                "SR 的条件是电平触发，自车会在第一帧就刹车"))
        if p["brake_time_s"] >= p["duration_s"]:
            issues.append(Issue("error", "event_after_end", "前车制动时刻不早于场景结束"))
        return issues

    def _predict(self, p, geom):
        pred = Prediction()
        xv = self.xosc_values(p, geom)
        v0 = p["ego_speed_mps"]
        ego = _Body(geom, xv["ego_s_m"], geom.t_ego, v0, p["ego_decel_mps2"])
        lead = _Body(geom, xv["lead_s_m"], geom.t_ego, v0, p["lead_decel_mps2"])
        bodies = {"hero": ego, "lead": lead}
        ev = {"lead_brake_start": None, "ego_brake_start": None, "lead_stop": None, "ego_stop": None,
              "ego_brake_distance_m": None}
        pred.events = ev
        dt, t = PREDICT_DT_S, 0.0
        _record(pred, t, geom, bodies)
        while t < p["duration_s"] - 1e-9:
            t += dt
            # 触发判断用上一步结束时的状态（SR 也是先读状态、再 tick 行为树）
            if ev["lead_brake_start"] is None and t > p["brake_time_s"] + 1e-9:
                ev["lead_brake_start"] = t
                lead.target = 0.0
            dist = geom.distance(ego.st, lead.st)
            if ev["ego_brake_start"] is None and dist < p["ego_brake_gap_m"]:
                ev["ego_brake_start"], ev["ego_brake_distance_m"] = t, dist
                ego.target = 0.0
            for name, body in (("ego", ego), ("lead", lead)):
                body.step(dt)
                if body.v == 0.0 and body.target == 0.0 and ev[f"{name}_stop"] is None:
                    ev[f"{name}_stop"] = t
            lon, lat = _lon_lat(geom, ego, lead)
            pred.min_center_gap_m = min(pred.min_center_gap_m, geom.distance(ego.st, lead.st))
            pred.collision |= _boxes_overlap(lon, lat, CAR_LENGTH_M, CAR_WIDTH_M, CAR_LENGTH_M, CAR_WIDTH_M)
            _record(pred, t, geom, bodies)
        return pred

    def _check_prediction(self, p, geom, pred):
        issues = []
        issues += _check_s_on_road(geom, "自车", pred.s_m["hero"])
        issues += _check_s_on_road(geom, "前车", pred.s_m["lead"])
        if pred.collision:
            issues.append(Issue("warning", "collision_predicted",
                                f"预测最小中心距 {pred.min_center_gap_m:.2f} m，近似车身会重叠（追尾）"))
        if pred.events["ego_stop"] is None:
            issues.append(Issue("warning", "not_completed", "场景时长内自车没有停下来"))
        return issues

    def _build(self, p, geom):
        site = geom.site
        hold = p["duration_s"]
        xv = self.xosc_values(p, geom)
        entities = xosc.Entities()
        entities.add_scenario_object("hero", _vehicle(EGO_BLUEPRINT, "ego_vehicle"))
        entities.add_scenario_object("lead", _vehicle(OTHER_BLUEPRINT, "simulation"))

        init = xosc.Init()
        for name, s_m, decel in (("hero", xv["ego_s_m"], p["ego_decel_mps2"]),
                                 ("lead", xv["lead_s_m"], p["lead_decel_mps2"])):
            init.add_init_action(name, _simple_controller(decel))
            init.add_init_action(name, xosc.TeleportAction(_lane_position(site.road_id, site.lane_id, s_m)))
            init.add_init_action(name, _speed_action(p["ego_speed_mps"], 0.0))

        lead_brake = _event("LeadBrakeEvent", "LeadBrakeAction", _speed_action(0.0, hold),
                            _time_trigger("LeadBrakeTime", p["brake_time_s"]))
        ego_brake = _event("EgoBrakeEvent", "EgoBrakeAction", _speed_action(0.0, hold),
                           _distance_trigger("EgoCloseToLead", "hero", "lead", p["ego_brake_gap_m"],
                                             xosc.Rule.lessThan))
        groups = [_maneuver_group("LeadManeuverGroup", "lead", [lead_brake]),
                  _maneuver_group("EgoManeuverGroup", "hero", [ego_brake])]
        return _assemble(self._osc_name(), self.name, entities, init, groups, p["duration_s"], site.map_name)


# --------------------------------------------------------------------------
# 2. 切入
# --------------------------------------------------------------------------
class CutIn(LogicalScenario):
    """相邻车道切入（cut-in），切入后减速。

    功能场景：自车在本车道行驶；相邻同向车道上一辆更快的车（cutter）从自车侧前方超过，
    纵向领先 cut_in_gap_m 时开始变道切入自车车道；变道完成后以 cutter_decel_mps2 减速到
    比自车慢 |cutter_final_rel_mps| 的速度；自车看到切入车减速、经过反应时间 ego_reaction_s 后，
    以 ego_decel_mps2 减速到切入车的最终速度。

    参数用相对量，取值范围也按道路 10 的长度（120 m）和 10 s 时长收紧，降低采样的拒绝率
    （LHS 30 个样本：改前绝对量 9 个合格，改后 25 个）：
      切入车速度     = ego_speed_mps + cutter_delta_speed_mps（Δv > 0：只有比自车快才能超过去）
      切入车最终速度 = ego_speed_mps + cutter_final_rel_mps（< 0：减到比自车慢，自车必须反应）

    距离的定义（都是沿自车车道中心线的弧长；切入车在相邻车道，取它在自车车道上的投影，
    即同一个 s 处的自车车道点）：
      cutter_start_ahead_m  t=0 时切入车领先自车多少
      cut_in_gap_m          切入车**开始横向移动**（横向进度 3%）时领先自车多少（想要的物理量）。
                            SR 的触发条件只能写 |Δs|（longitudinal 距离 = 两车路点的 s 差，取绝对值），
                            而且横向运动要在触发后约 5 m 才开始。生成器先按匀速算出"弧长领先量
                            达到 cut_in_gap_m"的时刻，往前倒推切入车走 5 m 的时间作为触发时刻，
                            把那一刻的 |Δs| 写进文件（见 xosc_values 的 trigger_ds_m）。
      lane_change_distance_m 写进 LaneChangeActionDynamics 的**名义值**。SR 实际的横向过程与它不成
                            稳定比例：同样写 25 m，实测越线点在触发后 10–22 m，取决于变道发生在弯道的哪里
                            （SR 驶向侧方路点走的是直线弦，弯道上弦向弯内偏）和车速。一致性表里标为
                            SR 实现偏差；预测用 sr_lane_change_path 按 SR 的机制几何地重建轨迹。

    为什么切入车必须比自车快：SR 的条件是电平触发（忽略 conditionEdge），|Δs| 只有从小于阈值
    增长到大于阈值，条件才会在中途变真。

    变道写法（SR v0.9.16，读码 + 实测）：
      * 只支持 LaneChangeTarget/RelativeTargetLane；value > 0 向左、< 0 向右（相对车辆行驶方向）。
      * LaneChangeActionDynamics 只有 dynamicsDimension="distance" 能用；"time" 时 SR 调用
        waypoint.next(inf)，客户端进程段错误。AbsoluteTargetLane 直接抛异常。
      * 越过车道分界线后再走 10 m，变道动作（CutInEvent）才算结束。
    切入车减速的触发：StoryboardElementStateCondition（CutInEvent 的 endTransition）。

    反应时间怎么表达：SR 把 Condition 的 delay 放在条件判断之前（模块说明第四节第 9 条），不能用。
    这里把反应时间换算进速度阈值：切入车减速度恒定，"开始减速后 τ 秒"等价于"速度降到
    切入车速度 − cutter_decel × τ 以下"，用 SpeedCondition（triggeringEntity = cutter）触发自车减速。
    要求 cutter_decel × τ ≥ 0.5 m/s（避开速度锯齿），且阈值高于最终速度（否则永远到不了）。
    实测的反应时间会因帧量化（±0.05 s）和控制器实际减速度偏大 4%–6% 而略短。
    """
    name = "cut_in"
    title = "相邻车道切入"
    description = ("相邻同向车道上更快的车从自车侧前方超车，领先到给定纵向间距时变道切入自车车道，"
                   "随后减速到比自车慢；自车在其减速后经过反应时间减速。")
    iso34502_label = "交通扰动 / 相邻车道车辆切入"
    roles = ("cutter",)
    default_site = Site(road_id=10, lane_id=-1, start_s_m=8.0)
    params = (
        ParamSpec("ego_speed_mps", "m/s", 5.0, 9.0, 8.33, "自车初速度"),
        ParamSpec("cutter_delta_speed_mps", "m/s", 2.0, 5.0, 2.78, "切入车比自车快多少（切入车速度 = 自车 + Δv）"),
        ParamSpec("cutter_start_ahead_m", "m", -3.0, 5.0, 3.0, "t=0 时切入车领先自车的弧长（负值表示在后）"),
        ParamSpec("cut_in_gap_m", "m", 8.0, 16.0, 12.0, "切入车开始横向移动时领先自车的弧长"),
        ParamSpec("lane_change_distance_m", "m", 15.0, 30.0, 20.0, "变道纵向距离（写进 xosc 的名义值）"),
        ParamSpec("cutter_final_rel_mps", "m/s", -4.0, -0.5, -3.33, "切入车最终速度相对自车速度（负值：比自车慢）"),
        ParamSpec("cutter_decel_mps2", "m/s^2", 2.0, 6.0, 4.0, "切入车减速度"),
        ParamSpec("ego_reaction_s", "s", 0.2, 1.0, 0.5, "切入车开始减速后自车的反应时间（换算成速度阈值）"),
        ParamSpec("ego_decel_mps2", "m/s^2", 3.0, 8.0, 5.0, "自车减速度"),
        DURATION_SPEC,
    )

    @staticmethod
    def cutter_speed_mps(p: dict) -> float:
        return p["ego_speed_mps"] + p["cutter_delta_speed_mps"]

    @staticmethod
    def cutter_final_speed_mps(p: dict) -> float:
        return p["ego_speed_mps"] + p["cutter_final_rel_mps"]

    @classmethod
    def ego_reaction_speed_mps(cls, p: dict) -> float:
        """自车开始反应时切入车的速度阈值（米/秒）：切入车速度 − cutter_decel × ego_reaction_s。"""
        return cls.cutter_speed_mps(p) - p["cutter_decel_mps2"] * p["ego_reaction_s"]

    def _design(self, p, geom):
        """匀速段的设计计算：返回 (触发时刻 s, 触发时的 |Δs| m, 开始横移的预计时刻 s)；算不出时为 None。

        两车匀速行驶（切入前都不变速），每 0.01 s 一步，找"切入车在自车车道上的投影领先自车
        cut_in_gap_m 弧长"的时刻 T_start；SR 触发后切入车约走 SR_LANE_CHANGE_START_M 才开始横移，
        所以触发时刻 T_trig = T_start − START / 切入车速度，写进文件的阈值是 T_trig 时的 |Δs|。
        """
        cutter_lane = geom.adjacent_same_direction_lane()
        dt = 0.01
        ego = _Body(geom, geom.s_ahead(0.0), geom.t_ego, p["ego_speed_mps"])
        cut = _Body(geom, geom.s_ahead(p["cutter_start_ahead_m"]), geom.lane_t[cutter_lane], self.cutter_speed_mps(p))
        hist = [(0.0, ego.s, cut.s)]
        t, t_start = 0.0, None
        while t < p["duration_s"]:
            if geom.direction * geom.lane_arc(ego.s, cut.s, geom.t_ego) >= p["cut_in_gap_m"]:
                t_start = t
                break
            ego.step(dt)
            cut.step(dt)
            t += dt
            hist.append((t, ego.s, cut.s))
        if t_start is None:
            return None
        t_trig = t_start - SR_LANE_CHANGE_START_M / self.cutter_speed_mps(p)
        if t_trig <= 0:
            return None
        k = int(round(t_trig / dt))
        _, es, cs = hist[k]
        return hist[k][0], abs(cs - es), t_start

    def xosc_values(self, p, geom):
        design = self._design(p, geom) if geom.adjacent_same_direction_lane() is not None else None
        return {"ego_s_m": geom.s_ahead(0.0), "cutter_s_m": geom.s_ahead(p["cutter_start_ahead_m"]),
                "cutter_lane_id": geom.adjacent_same_direction_lane(),
                "cutter_speed_mps": self.cutter_speed_mps(p),
                "cutter_final_speed_mps": self.cutter_final_speed_mps(p),
                "trigger_ds_m": None if design is None else design[1],
                "ego_reaction_speed_mps": self.ego_reaction_speed_mps(p)}

    def _check_logic(self, p, geom):
        issues = []
        if geom.adjacent_same_direction_lane() is None:
            return [Issue("error", "no_adjacent_lane", f"车道 {geom.site.lane_id} 旁边没有同向行车道，无法切入")]
        xv = self.xosc_values(p, geom)
        if xv["trigger_ds_m"] is None:
            issues.append(Issue("error", "trigger_infeasible",
                                "按匀速算，切入车在场景时长内追不到 cut_in_gap_m，或者起点已经离它太近"
                                "（触发时刻 ≤ 0）"))
        elif abs(xv["cutter_s_m"] - xv["ego_s_m"]) >= xv["trigger_ds_m"]:
            issues.append(Issue("error", "trigger_at_start",
                                "初始 |Δs| 已经 ≥ 写进文件的触发阈值：SR 的条件电平触发，第一帧就会变道"))
        dv = p["cutter_decel_mps2"] * p["ego_reaction_s"]
        if dv < MIN_SPEED_TRIGGER_MARGIN_MPS:
            issues.append(Issue("error", "reaction_threshold_too_close",
                                f"反应阈值只比切入车巡航速度低 {dv:.2f} m/s，速度波动会让自车提前反应"))
        if self.ego_reaction_speed_mps(p) <= self.cutter_final_speed_mps(p) + 0.1:
            issues.append(Issue("error", "reaction_never_fires",
                                "反应阈值不高于切入车最终速度：切入车减速完了也达不到阈值，自车不会反应"))
        return issues

    def _predict(self, p, geom):
        pred = Prediction()
        xv = self.xosc_values(p, geom)
        cutter_lane = xv["cutter_lane_id"]
        t_ego, t_cut0 = geom.t_ego, geom.lane_t[cutter_lane]
        ego = _Body(geom, xv["ego_s_m"], t_ego, p["ego_speed_mps"], p["ego_decel_mps2"])
        cut = _Body(geom, xv["cutter_s_m"], t_cut0, xv["cutter_speed_mps"], p["cutter_decel_mps2"])
        bodies = {"hero": ego, "cutter": cut}
        ev = {"cut_in_trigger": None, "lane_change_start": None, "lane_crossing": None, "lane_change_end": None,
              "cutter_brake_start": None, "ego_brake_start": None,
              "gap_at_lane_change_start_m": None, "min_longitudinal_gap_in_lane_m": None}
        pred.events = ev
        d_trigger = d_cross = None
        path = None                      # 触发后按 SR 机制重建的变道轨迹 [(路程, s, t)]
        lane_dy = abs(t_cut0 - t_ego)    # 两车道中心的横向距离
        trigger_ds = xv["trigger_ds_m"] if xv["trigger_ds_m"] is not None else math.inf
        dt, t = PREDICT_DT_S, 0.0
        _record(pred, t, geom, bodies)
        min_gap_overlap = math.inf
        while t < p["duration_s"] - 1e-9:
            t += dt
            # SR 的 longitudinal 距离：|两车路点的 s 差|
            if ev["cut_in_trigger"] is None and abs(cut.s - ego.s) > trigger_ds:
                ev["cut_in_trigger"], d_trigger = t, cut.travel_m
                path = sr_lane_change_path(geom, cut.s, t_cut0, t_ego, p["lane_change_distance_m"])
            if ev["cutter_brake_start"] is None and d_cross is not None \
                    and cut.travel_m - d_cross >= SR_LANE_CHANGE_SETTLE_M:
                ev["cutter_brake_start"] = t
                cut.target = xv["cutter_final_speed_mps"]
            if ev["ego_brake_start"] is None and ev["cutter_brake_start"] is not None \
                    and cut.v < xv["ego_reaction_speed_mps"]:
                ev["ego_brake_start"] = t
                ego.target = min(p["ego_speed_mps"], xv["cutter_final_speed_mps"])
            ego.step(dt)
            cut.step(dt)
            if path is not None:
                d = cut.travel_m - d_trigger
                if d <= path[-1][0]:
                    # 沿重建的变道轨迹走（轨迹按路程参数化，与切入车途中是否减速无关）
                    i = min(int(d / (path[1][0] - path[0][0])), len(path) - 2)
                    (d0, s0, t0), (d1, s1, t1) = path[i], path[i + 1]
                    w = (d - d0) / (d1 - d0)
                    cut.s, cut.t = s0 + w * (s1 - s0), t0 + w * (t1 - t0)
                else:
                    cut.t = t_ego
                progress = abs(cut.t - t_cut0) / lane_dy
                if ev["lane_change_start"] is None and progress >= 0.03:
                    ev["lane_change_start"] = t
                    ev["gap_at_lane_change_start_m"] = _lon_lat(geom, ego, cut)[0]
                if ev["lane_crossing"] is None and progress >= 0.5:
                    ev["lane_crossing"], d_cross = t, cut.travel_m
                if ev["lane_change_end"] is None and progress >= 0.97:
                    ev["lane_change_end"] = t
            lon, lat = _lon_lat(geom, ego, cut)
            pred.min_center_gap_m = min(pred.min_center_gap_m, geom.distance(ego.st, cut.st))
            if abs(lat) < CAR_WIDTH_M:            # 横向有重叠时的纵向中心距
                min_gap_overlap = min(min_gap_overlap, lon)
            pred.collision |= _boxes_overlap(lon, lat, CAR_LENGTH_M, CAR_WIDTH_M, CAR_LENGTH_M, CAR_WIDTH_M)
            _record(pred, t, geom, bodies)
        ev["min_longitudinal_gap_in_lane_m"] = None if math.isinf(min_gap_overlap) else min_gap_overlap
        return pred

    def _check_prediction(self, p, geom, pred):
        issues = []
        issues += _check_s_on_road(geom, "自车", pred.s_m["hero"])
        issues += _check_s_on_road(geom, "切入车", pred.s_m["cutter"])
        if pred.collision:
            issues.append(Issue("warning", "collision_predicted", "预测切入车与自车的近似车身会重叠"))
        if pred.events["cutter_brake_start"] is None:
            issues.append(Issue("warning", "not_completed", "场景时长内变道没有完成（切入车没有开始减速）"))
        gap = pred.events["gap_at_lane_change_start_m"]
        if gap is not None and abs(gap - p["cut_in_gap_m"]) > 1.0:
            # |Δs| 与弧长领先量不同步（弯道上相对速度很小时可能出现），触发点会偏
            issues.append(Issue("warning", "trigger_mismatch",
                                f"按 SR 的 |Δs| 触发，预测开始横移时的领先量 {gap:.1f} m，与设定 {p['cut_in_gap_m']} m 相差超过 1 m"))
        return issues

    def _build(self, p, geom):
        site = geom.site
        hold = p["duration_s"]
        xv = self.xosc_values(p, geom)
        if xv["trigger_ds_m"] is None:
            raise ValueError("cut_in 的参数算不出触发阈值（先用 check() 检查）")
        cutter_lane = xv["cutter_lane_id"]
        # 向左（内侧）切入还是向右：切入车在自车右侧（横向为负）就要向左变道，value=+1
        target_rel = 1 if geom.lateral_left_m(cutter_lane) < 0 else -1
        final_speed = xv["cutter_final_speed_mps"]

        entities = xosc.Entities()
        entities.add_scenario_object("hero", _vehicle(EGO_BLUEPRINT, "ego_vehicle"))
        entities.add_scenario_object("cutter", _vehicle(OTHER_BLUEPRINT, "simulation"))

        init = xosc.Init()
        init.add_init_action("hero", _simple_controller(p["ego_decel_mps2"]))
        init.add_init_action("hero", xosc.TeleportAction(_lane_position(site.road_id, site.lane_id, xv["ego_s_m"])))
        init.add_init_action("hero", _speed_action(p["ego_speed_mps"], 0.0))
        init.add_init_action("cutter", _simple_controller(p["cutter_decel_mps2"]))
        init.add_init_action("cutter", xosc.TeleportAction(
            _lane_position(site.road_id, cutter_lane, xv["cutter_s_m"])))
        init.add_init_action("cutter", _speed_action(xv["cutter_speed_mps"], 0.0))

        lane_change = xosc.RelativeLaneChangeAction(
            target_rel, "cutter",
            xosc.TransitionDynamics(xosc.DynamicsShapes.linear, xosc.DynamicsDimension.distance,
                                    _fmt(p["lane_change_distance_m"])))
        cut_in = _event("CutInEvent", "CutInAction", lane_change,
                        _distance_trigger("CutterAheadOfEgo", "hero", "cutter", xv["trigger_ds_m"],
                                          xosc.Rule.greaterThan, xosc.RelativeDistanceType.longitudinal))
        after_cut_in = xosc.ValueTrigger(
            "CutInFinished", 0, xosc.ConditionEdge.rising,
            xosc.StoryboardElementStateCondition(xosc.StoryboardElementType.event, "CutInEvent",
                                                 xosc.StoryboardElementState.endTransition))
        cutter_brake = _event("CutterBrakeEvent", "CutterBrakeAction", _speed_action(final_speed, hold), after_cut_in)
        # 自车的反应：切入车速度降到阈值以下（= 开始减速 ego_reaction_s 秒后）。不用 Condition 的 delay。
        ego_react = xosc.EntityTrigger(
            "EgoReactsToCutterBraking", 0, xosc.ConditionEdge.rising,
            xosc.SpeedCondition(_fmt(xv["ego_reaction_speed_mps"]), xosc.Rule.lessThan), "cutter")
        ego_brake = _event("EgoBrakeEvent", "EgoBrakeAction",
                           _speed_action(min(p["ego_speed_mps"], final_speed), hold), ego_react)
        groups = [_maneuver_group("CutterManeuverGroup", "cutter", [cut_in, cutter_brake]),
                  _maneuver_group("EgoManeuverGroup", "hero", [ego_brake])]
        return _assemble(self._osc_name(), self.name, entities, init, groups, p["duration_s"], site.map_name)


# --------------------------------------------------------------------------
# 3. 行人横穿
# --------------------------------------------------------------------------
class PedestrianCrossing(LogicalScenario):
    """行人横穿（pedestrian crossing）。

    功能场景：行人站在路边（自车行驶方向右侧或左侧的路肩上），自车接近到 trigger_distance_m
    时行人以 walker_speed_mps 横穿；自车在与行人的距离小于 ego_brake_distance_m 时制动到停。

    距离的定义：
      walker_ahead_m        行人在自车车道上的投影（同一个 s 处的自车车道中心点）领先自车起点的
                            弧长。行人沿法线横穿，所以这也是"自车开到行人横穿线要走多远"。
      trigger_distance_m、ego_brake_distance_m
                            自车与行人中心的直线距离，包含横向分量——SR 的 cartesianDistance。

    行人起点用路肩车道（Town10 是 ±3 号车道，2 m 宽）的 LanePosition，offset=0；
    朝向用相对车道方向的 h=+π/2（朝左）。为什么两侧都是 +π/2：路肩车道的方向跟着车道编号的符号走，
    右侧路肩顺着自车方向，朝左就是朝向路中；左侧路肩逆着自车方向，它的"左"也指向路中（实测两侧都对）。
    行人用 SR 默认的行人控制器：沿自身朝向以目标速度行走，不会自己停下；起步有约 0.5 s 的加速。
    反应时间同样不用 Condition 的 delay：ego_brake_distance_m 就是"开始踩刹车时的距离"，
    想要"距离 D 时看到、τ 秒后踩刹车"，写 D − ego_speed × τ。
    """
    name = "pedestrian_crossing"
    title = "行人横穿"
    description = ("行人在自车接近到给定距离时从路边横穿车道；"
                   "自车在与行人的距离小于阈值时制动到停止。")
    iso34502_label = "交通扰动 / 行人横穿"
    roles = ("walker",)
    default_site = Site(road_id=10, lane_id=-1, start_s_m=40.0)
    params = (
        ParamSpec("ego_speed_mps", "m/s", 5.0, 12.0, 8.33, "自车初速度"),
        ParamSpec("walker_ahead_m", "m", 30.0, 60.0, 45.0, "行人横穿线在自车起点前方的弧长（沿自车车道）"),
        ParamSpec("walker_speed_mps", "m/s", 0.8, 2.5, 1.5, "行人横穿速度"),
        ParamSpec("trigger_distance_m", "m", 15.0, 40.0, 25.0, "自车与行人的中心直线距离小于它时行人起步"),
        ParamSpec("ego_brake_distance_m", "m", 10.0, 25.0, 15.0, "自车与行人的中心直线距离小于它时自车制动"),
        ParamSpec("ego_decel_mps2", "m/s^2", 3.0, 8.0, 5.0, "自车减速度"),
        ParamSpec("side", "", 0.0, 0.0, "right", "行人从自车行驶方向的哪一侧出发", choices=("right", "left")),
        DURATION_SPEC,
    )

    def xosc_values(self, p, geom):
        return {"ego_s_m": geom.s_ahead(0.0), "walker_s_m": geom.s_ahead(p["walker_ahead_m"]),
                "walker_lane_id": geom.curb_lane(p["side"])}

    def _check_logic(self, p, geom):
        issues = []
        xv = self.xosc_values(p, geom)
        curb = xv["walker_lane_id"]
        if curb is None:
            return [Issue("error", "no_curb_lane", f"{p['side']} 侧找不到行车道外的路肩/人行道车道")]
        d0 = geom.distance((xv["ego_s_m"], geom.t_ego), (xv["walker_s_m"], geom.lane_t[curb]))
        if d0 <= p["trigger_distance_m"]:
            issues.append(Issue("error", "trigger_at_start",
                                f"初始中心距 {d0:.1f} m 不大于触发距离 {p['trigger_distance_m']} m，行人第一帧就起步"))
        if p["ego_brake_distance_m"] >= p["trigger_distance_m"]:
            issues.append(Issue("error", "brake_before_trigger",
                                "自车制动距离 ≥ 行人触发距离：自车会在行人起步前就刹车，与功能场景不符"))
        return issues

    def _predict(self, p, geom):
        pred = Prediction()
        xv = self.xosc_values(p, geom)
        t_ego = geom.t_ego
        t_w0 = geom.lane_t[xv["walker_lane_id"]]
        ego = _Body(geom, xv["ego_s_m"], t_ego, p["ego_speed_mps"], p["ego_decel_mps2"])
        walker_s, walker_t, walker_v = xv["walker_s_m"], t_w0, 0.0
        toward_center = -1.0 if t_w0 > t_ego else 1.0     # t 方向上朝路中走
        ev = {"walker_start": None, "ego_brake_start": None, "ego_stop": None, "walker_enters_ego_path": None}
        pred.events = ev

        def rec(t):
            _record(pred, t, geom, {"hero": ego}, {"walker": (walker_s, walker_t, walker_v)})

        dt, t = PREDICT_DT_S, 0.0
        rec(t)
        half_band = CAR_WIDTH_M / 2 + WALKER_RADIUS_M
        while t < p["duration_s"] - 1e-9:
            t += dt
            dist = geom.distance(ego.st, (walker_s, walker_t))
            if ev["walker_start"] is None and dist < p["trigger_distance_m"]:
                ev["walker_start"] = t
                walker_v = p["walker_speed_mps"]
            if ev["ego_brake_start"] is None and dist < p["ego_brake_distance_m"]:
                ev["ego_brake_start"] = t
                ego.target = 0.0
            ego.step(dt)
            walker_t += toward_center * walker_v * dt
            if ev["walker_enters_ego_path"] is None and abs(walker_t - t_ego) < half_band:
                ev["walker_enters_ego_path"] = t
            if ego.v == 0.0 and ego.target == 0.0 and ev["ego_stop"] is None:
                ev["ego_stop"] = t
            lon = geom.direction * geom.lane_arc(ego.s, walker_s, t_ego)
            lat = walker_t - t_ego
            pred.min_center_gap_m = min(pred.min_center_gap_m, geom.distance(ego.st, (walker_s, walker_t)))
            pred.collision |= _boxes_overlap(lon, lat, CAR_LENGTH_M, CAR_WIDTH_M,
                                             2 * WALKER_RADIUS_M, 2 * WALKER_RADIUS_M)
            rec(t)
        return pred

    def _check_prediction(self, p, geom, pred):
        issues = []
        issues += _check_s_on_road(geom, "自车", pred.s_m["hero"])
        issues += _check_s_on_road(geom, "行人", pred.s_m["walker"], margin_m=WALKER_RADIUS_M)
        if pred.collision:
            issues.append(Issue("warning", "collision_predicted", "预测自车会撞到行人"))
        if pred.events["ego_stop"] is None:
            issues.append(Issue("warning", "not_completed", "场景时长内自车没有停下来（可能行人还没走到，或自车已经开过去）"))
        if pred.events["walker_enters_ego_path"] is None:
            issues.append(Issue("warning", "walker_never_in_lane", "场景时长内行人没有走进自车的行驶范围"))
        return issues

    def _build(self, p, geom):
        site = geom.site
        hold = p["duration_s"]
        xv = self.xosc_values(p, geom)
        entities = xosc.Entities()
        entities.add_scenario_object("hero", _vehicle(EGO_BLUEPRINT, "ego_vehicle"))
        entities.add_scenario_object("walker", _pedestrian(WALKER_BLUEPRINT))

        init = xosc.Init()
        init.add_init_action("hero", _simple_controller(p["ego_decel_mps2"]))
        init.add_init_action("hero", xosc.TeleportAction(_lane_position(site.road_id, site.lane_id, xv["ego_s_m"])))
        init.add_init_action("hero", _speed_action(p["ego_speed_mps"], 0.0))
        init.add_init_action("walker", xosc.TeleportAction(
            _lane_position(site.road_id, xv["walker_lane_id"], xv["walker_s_m"], heading_rel_rad=math.pi / 2)))

        walk = _event("WalkerCrossEvent", "WalkerCrossAction", _speed_action(p["walker_speed_mps"], hold),
                      _distance_trigger("EgoNearWalker", "hero", "walker", p["trigger_distance_m"],
                                        xosc.Rule.lessThan))
        stop = _event("EgoBrakeEvent", "EgoBrakeAction", _speed_action(0.0, hold),
                      _distance_trigger("EgoCloseToWalker", "hero", "walker", p["ego_brake_distance_m"],
                                        xosc.Rule.lessThan))
        groups = [_maneuver_group("WalkerManeuverGroup", "walker", [walk]),
                  _maneuver_group("EgoManeuverGroup", "hero", [stop])]
        return _assemble(self._osc_name(), self.name, entities, init, groups, p["duration_s"], site.map_name)


# --------------------------------------------------------------------------
# 注册表
# --------------------------------------------------------------------------
LOGICAL_SCENARIOS: Dict[str, LogicalScenario] = {
    s.name: s for s in (LeadBrake(), CutIn(), PedestrianCrossing())
}


def get_logical(name: str) -> LogicalScenario:
    try:
        return LOGICAL_SCENARIOS[name]
    except KeyError:
        raise KeyError(f"没有逻辑场景 {name!r}，可选：{sorted(LOGICAL_SCENARIOS)}") from None
