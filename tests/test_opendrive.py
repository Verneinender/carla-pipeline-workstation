"""OpenDRIVE 读取模块的单元测试。不需要 CARLA，也不依赖 data/ 下的地图文件。

每个测试用字符串手写一个很小的 .xodr，选手算就知道答案的情形：
直路、四分之一圆、线段接圆弧、车道段切换、线性变宽、laneOffset。
运行：pytest -q tests/test_opendrive.py
"""
import math

import pytest

from scenarios import opendrive as odr


def _road(road_id, length, geometry_xml, lanes_xml, junction=-1, extra=""):
    """拼一条 <road>。几何和车道部分由调用方给出，省得每个测试重复样板。"""
    return f"""
    <road name="Road {road_id}" length="{length}" id="{road_id}" junction="{junction}">
        {extra}
        <planView>{geometry_xml}</planView>
        <lanes>{lanes_xml}</lanes>
    </road>"""


def _xodr(*roads, junctions=""):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
    <header revMajor="1" revMinor="4" name="test"/>
    {''.join(roads)}
    {junctions}
</OpenDRIVE>"""


def _lane(lane_id, width, lane_type="driving", b=0.0):
    return (f'<lane id="{lane_id}" type="{lane_type}" level="false">'
            f'<width sOffset="0" a="{width}" b="{b}" c="0" d="0"/></lane>')


CENTER = '<center><lane id="0" type="none" level="false"/></center>'
# 左右各一条 3.5 m 行车道的车道段
TWO_LANES = f"""<laneSection s="0">
    <left>{_lane(1, 3.5)}</left>{CENTER}<right>{_lane(-1, 3.5)}</right>
</laneSection>"""

# 道路 1：从原点出发沿 +x 的 100 m 直路，左右各一条 3.5 m 行车道，限速 30 mph
STRAIGHT = _road(
    1, 100.0,
    '<geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>',
    TWO_LANES,
    extra='<link><successor elementType="junction" elementId="7"/></link>'
          '<type s="0" type="town"><speed max="30" unit="mph"/></type>',
)


@pytest.fixture
def straight():
    return odr.parse_opendrive(_xodr(STRAIGHT)).roads[1]


# --------------------------------------------------------------------------
# 直路：s/t 坐标与车道编号
# --------------------------------------------------------------------------
def test_straight_reference_line(straight):
    # 沿 +x 的直线：参考线上 s 处就在 (s, 0)，朝向 0
    assert straight.reference_point(30.0) == pytest.approx((30.0, 0.0, 0.0))
    assert straight.reference_point(100.0) == pytest.approx((100.0, 0.0, 0.0))


def test_straight_lane_centers(straight):
    # 车道中心 = 参考线 ± 半个车道宽。-1 车道在右侧（t < 0），面朝 +x 时右侧是 -y：
    #   t(-1) = -(0 + 3.5/2) = -1.75 → (30, -1.75)
    #   t(+1) = +(0 + 3.5/2) = +1.75 → (30, +1.75)
    assert straight.lane_width(-1, 30.0) == pytest.approx(3.5)
    assert straight.lane_center_t(-1, 30.0) == pytest.approx(-1.75)
    assert straight.lane_center_t(1, 30.0) == pytest.approx(1.75)
    assert straight.lane_center_point(-1, 30.0) == pytest.approx((30.0, -1.75, 0.0))
    assert straight.lane_center_point(1, 30.0) == pytest.approx((30.0, 1.75, 0.0))


def test_driving_direction_rht(straight):
    # 靠右行驶：右侧（负编号）顺着 s 走，左侧（正编号）逆着 s 走
    assert straight.driving_direction(-1) == 1
    assert straight.driving_direction(1) == -1
    with pytest.raises(ValueError):
        straight.driving_direction(0)


def test_driving_direction_lht():
    # 靠左行驶的道路正好相反
    xodr = _xodr(STRAIGHT.replace('junction="-1">', 'junction="-1" rule="LHT">'))
    road = odr.parse_opendrive(xodr).roads[1]
    assert road.rule == "LHT"
    assert road.driving_direction(-1) == -1
    assert road.driving_direction(1) == 1


def test_road_metadata(straight):
    # 30 mph = 30 × 0.44704 = 13.4112 m/s
    assert straight.speed_limit_mps == pytest.approx(13.4112)
    assert straight.successor == odr.RoadLink("junction", 7, None)
    assert straight.predecessor is None
    assert not straight.in_junction


def test_s_out_of_range(straight):
    with pytest.raises(ValueError):
        straight.reference_point(100.5)
    with pytest.raises(KeyError):
        straight.lane_center_t(-2, 10.0)  # 没有 -2 车道


# --------------------------------------------------------------------------
# 圆弧
# --------------------------------------------------------------------------
def _arc_road(curvature, length):
    return odr.parse_opendrive(_xodr(_road(
        2, length,
        f'<geometry s="0" x="0" y="0" hdg="0" length="{length}"><arc curvature="{curvature}"/></geometry>',
        TWO_LANES,
    ))).roads[2]


def test_left_arc_quarter_circle():
    # 曲率 0.02 → 半径 50 m，左转，圆心在起点左侧 50 m 处，即 (0, 50)。
    # 四分之一圆周长 = 2π·50/4 = 25π ≈ 78.54 m。走完后到达圆心正右方……
    # 从 (0,0) 朝 +x 出发绕 (0,50) 逆时针转 90°，到达 (50, 50)，朝向 +y（π/2）。
    quarter = 25.0 * math.pi
    road = _arc_road(0.02, quarter)
    x, y, hdg = road.reference_point(quarter)
    assert (x, y, hdg) == pytest.approx((50.0, 50.0, math.pi / 2))
    # 走一半（45°）：在圆上 (50 sin45°, 50 - 50 cos45°) = (35.355, 14.645)
    x, y, hdg = road.reference_point(quarter / 2)
    assert (x, y) == pytest.approx((50 * math.sqrt(0.5), 50 - 50 * math.sqrt(0.5)))
    assert hdg == pytest.approx(math.pi / 4)


def test_left_arc_lane_offsets_are_concentric_circles():
    # 弯道上，左侧（内侧）车道中心在半径 50 - 1.75 的圆上，右侧（外侧）在 50 + 1.75 的圆上。
    quarter = 25.0 * math.pi
    road = _arc_road(0.02, quarter)
    for lane_id, radius in ((1, 48.25), (-1, 51.75)):
        x, y, _ = road.lane_center_point(lane_id, 20.0)
        assert math.hypot(x - 0.0, y - 50.0) == pytest.approx(radius)
    # 终点处朝向 +y，左侧是 -x：+1 车道中心在 (50 - 1.75, 50)
    assert road.lane_center_point(1, quarter)[:2] == pytest.approx((48.25, 50.0))


def test_right_arc_quarter_circle():
    # 曲率 -0.02：向右转，圆心在起点右侧 50 m，即 (0, -50)。
    # 顺时针转 90° 后到达 (50, -50)，朝向 -y（-π/2）。
    quarter = 25.0 * math.pi
    road = _arc_road(-0.02, quarter)
    assert road.reference_point(quarter) == pytest.approx((50.0, -50.0, -math.pi / 2))


# --------------------------------------------------------------------------
# 线段接圆弧：跨段时 s 的换算
# --------------------------------------------------------------------------
def test_line_then_arc():
    # 前 20 m 沿 +x 的直线，到 (20, 0) 后接半径 50 m 的左转四分之一圆。
    # 圆弧段的 s 从 20 开始，所以道路上 s = 20 + 25π 处 = 圆弧走完 25π，
    # 位置 = (20, 0) + (50, 50) = (70, 50)，朝向 π/2。
    quarter = 25.0 * math.pi
    geometry = (
        '<geometry s="0" x="0" y="0" hdg="0" length="20"><line/></geometry>'
        f'<geometry s="20" x="20" y="0" hdg="0" length="{quarter}"><arc curvature="0.02"/></geometry>'
    )
    road = odr.parse_opendrive(_xodr(_road(3, 20 + quarter, geometry, TWO_LANES))).roads[3]
    assert road.reference_point(10.0) == pytest.approx((10.0, 0.0, 0.0))     # 还在直线上
    assert road.reference_point(20.0) == pytest.approx((20.0, 0.0, 0.0))     # 交界点
    assert road.reference_point(20.0 + quarter) == pytest.approx((70.0, 50.0, math.pi / 2))


# --------------------------------------------------------------------------
# 车道段、变宽、laneOffset
# --------------------------------------------------------------------------
def test_lane_section_switch():
    # 前 50 m 右侧一条车道（-1，宽 3 m）；从 s = 50 起多出 -2 车道（宽 4 m）。
    lanes = f"""
    <laneSection s="0">{CENTER}<right>{_lane(-1, 3.0)}</right></laneSection>
    <laneSection s="50">{CENTER}<right>{_lane(-1, 3.0)}{_lane(-2, 4.0)}</right></laneSection>"""
    road = odr.parse_opendrive(_xodr(_road(
        4, 100, '<geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>', lanes,
    ))).roads[4]
    assert road.lane_section_at(10.0).s == 0.0
    assert road.lane_section_at(50.0).s == 50.0   # 新车道段"从 s 开始生效"
    with pytest.raises(KeyError):
        road.lane_center_t(-2, 10.0)               # 前半段还没有 -2 车道
    # -2 车道中心 = -(内侧 -1 车道的 3 m + 自身 4 m 的一半) = -5
    assert road.lane_center_t(-2, 70.0) == pytest.approx(-5.0)
    # -2 只在后半段存在，所以"全程可用"的行车道只有 -1
    assert road.driving_lane_ids() == [-1]


def test_linearly_widening_lane():
    # 第二个车道段从 s = 40 开始，其中 -1 车道宽 3 + 0.02·ds（ds 从车道段起点量起）：
    #   s = 90 → ds = 50 → 宽 3 + 1 = 4 m，中心 t = -2
    # 第一段里还有一条 sOffset = 10 的宽度记录，检验 ds 是从记录起点量起的：
    #   s = 30 → 生效的是 sOffset=10 那条，ds = 20 → 宽 2 + 0.05·20 = 3 m
    lanes = f"""
    <laneSection s="0">{CENTER}<right><lane id="-1" type="driving" level="false">
        <width sOffset="0" a="2" b="0" c="0" d="0"/>
        <width sOffset="10" a="2" b="0.05" c="0" d="0"/>
    </lane></right></laneSection>
    <laneSection s="40">{CENTER}<right>{_lane(-1, 3.0, b=0.02)}</right></laneSection>"""
    road = odr.parse_opendrive(_xodr(_road(
        5, 100, '<geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>', lanes,
    ))).roads[5]
    assert road.lane_width(-1, 5.0) == pytest.approx(2.0)
    assert road.lane_width(-1, 30.0) == pytest.approx(3.0)
    assert road.lane_width(-1, 90.0) == pytest.approx(4.0)
    assert road.lane_center_t(-1, 90.0) == pytest.approx(-2.0)


def test_lane_offset_shifts_all_lanes():
    # laneOffset = 0.5 + 0.01·ds（从 s=0 量起）：s = 50 处 0 号车道左移 1.0 m。
    #   +1 车道中心 t = 1.0 + 1.75 = 2.75，-1 车道 t = 1.0 - 1.75 = -0.75
    # 第二条记录从 s = 80 起是常数 -1：s = 90 处 -1 车道 t = -1 - 1.75 = -2.75
    lanes = ('<laneOffset s="0" a="0.5" b="0.01" c="0" d="0"/>'
             '<laneOffset s="80" a="-1" b="0" c="0" d="0"/>' + TWO_LANES)
    road = odr.parse_opendrive(_xodr(_road(
        6, 100, '<geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry>', lanes,
    ))).roads[6]
    assert road.lane_offset(50.0) == pytest.approx(1.0)
    assert road.lane_center_t(1, 50.0) == pytest.approx(2.75)
    assert road.lane_center_t(-1, 50.0) == pytest.approx(-0.75)
    assert road.lane_center_t(-1, 90.0) == pytest.approx(-2.75)
    assert road.lane_center_point(-1, 90.0) == pytest.approx((90.0, -2.75, 0.0))


def test_rotated_road_left_normal():
    # 朝向 +y（hdg = π/2）的直路，从 (10, 0) 出发。面朝 +y 时左侧是 -x，
    # 所以 +1 车道中心在 x = 10 - 1.75，-1 车道在 x = 10 + 1.75。
    road = odr.parse_opendrive(_xodr(_road(
        7, 50, f'<geometry s="0" x="10" y="0" hdg="{math.pi / 2}" length="50"><line/></geometry>',
        TWO_LANES,
    ))).roads[7]
    assert road.lane_center_point(1, 20.0)[:2] == pytest.approx((8.25, 20.0))
    assert road.lane_center_point(-1, 20.0)[:2] == pytest.approx((11.75, 20.0))


# --------------------------------------------------------------------------
# 不支持的几何
# --------------------------------------------------------------------------
def test_spiral_raises_not_implemented():
    road = odr.parse_opendrive(_xodr(_road(
        8, 30, '<geometry s="0" x="0" y="0" hdg="0" length="30">'
               '<spiral curvStart="0" curvEnd="0.02"/></geometry>', TWO_LANES,
    ))).roads[8]
    # 解析不出错（这样含 spiral 的地图也能统计、选址），求点时才报错
    assert road.geometries[0].kind == "spiral"
    with pytest.raises(NotImplementedError, match="spiral"):
        road.reference_point(10.0)


# --------------------------------------------------------------------------
# 路网：统计与选址
# --------------------------------------------------------------------------
def _network_for_sites():
    line = lambda length: f'<geometry s="0" x="0" y="0" hdg="0" length="{length}"><line/></geometry>'
    sidewalk_only = f"""<laneSection s="0">{CENTER}<right>{_lane(-1, 2.0, "sidewalk")}</right></laneSection>"""
    return odr.parse_opendrive(_xodr(
        _road(1, 80, line(80), TWO_LANES),
        _road(2, 150, line(150), TWO_LANES),
        _road(3, 200, line(200), TWO_LANES, junction=9),   # 最长，但在路口内
        _road(4, 30, line(30), TWO_LANES),                  # 太短
        _road(5, 120, line(120), sidewalk_only),            # 没有行车道
        junctions='<junction id="9" name="J"/>',
    ))


def test_find_driving_sites_filters_and_sorts():
    sites = _network_for_sites().find_driving_sites(min_length_m=50)
    # 路口内的 3、太短的 4、没有行车道的 5 都被排除；剩下按长度从长到短
    assert [s.road_id for s in sites] == [2, 1]
    assert sites[0].lanes_with_s == [-1]
    assert sites[0].lanes_against_s == [1]
    assert sites[0].length_m == pytest.approx(150.0)
    # 要求同方向至少两条行车道：这两条路每个方向只有一条，全部排除
    assert _network_for_sites().find_driving_sites(50, min_driving_lanes_same_direction=2) == []


def test_summary_counts():
    summary = _network_for_sites().summary()
    assert summary["num_roads"] == 5
    assert summary["num_junction_roads"] == 1
    assert summary["num_junctions"] == 1
    assert summary["geometry_kinds"] == {"line": 5}
    # 4 条路各有 +1/-1 两条行车道，1 条路只有一条人行道；0 号车道不计
    assert summary["lane_types"] == {"driving": 8, "sidewalk": 1}


# --------------------------------------------------------------------------
# OpenDRIVE → CARLA
# --------------------------------------------------------------------------
def test_opendrive_to_carla_signs():
    # y 取反、朝向取反：OpenDRIVE 里朝北（+y，hdg = 90°）的点，在 CARLA 里 y 为负、yaw = -90°
    assert odr.opendrive_to_carla(3.0, 4.0, math.pi / 2) == pytest.approx((3.0, -4.0, -90.0))
    assert odr.opendrive_to_carla(0.0, -2.0, 0.0) == pytest.approx((0.0, 2.0, 0.0))
    # 正编号车道行驶方向 = hdg + 180°：hdg = 30° 的道路上，+1 车道车头朝 210°，
    # CARLA 里 yaw = -210° ≡ 150°（归一化到 (-180, 180]）
    _, _, yaw = odr.opendrive_to_carla(0.0, 0.0, math.radians(30.0) + math.pi)
    assert yaw == pytest.approx(150.0)
    # 正好 ±180° 统一表示成 +180°
    assert odr.opendrive_to_carla(0.0, 0.0, math.pi)[2] == pytest.approx(180.0)
