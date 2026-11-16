"""逻辑场景、采样、一致性检查的单元测试。不需要 CARLA 服务器，也不依赖 data/ 下的地图文件。

运行：pytest -q tests/test_scenarios.py
"""
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from scenarios import conformance as cf
from scenarios import logical as lg
from scenarios import sampling as sp

ALL = list(lg.LOGICAL_SCENARIOS.values())
SR_XSD = Path(os.path.expanduser("~/carla/scenario_runner/srunner/openscenario/OpenSCENARIO.xsd"))
EXAMPLES = Path(__file__).resolve().parents[1] / "scenarios" / "examples"


def _root(logical, params=None, site=None) -> ET.Element:
    return ET.fromstring(logical.to_xml(params, site).encode("utf-8"))


# --------------------------------------------------------------------------
# 采样
# --------------------------------------------------------------------------
def _specs2():
    return (lg.ParamSpec("a", "m", 0.0, 1.0, 0.5, ""), lg.ParamSpec("b", "s", 10.0, 20.0, 15.0, ""))


def test_lhs_is_deterministic_and_seed_dependent():
    specs = lg.LeadBrake().sampled_params
    assert sp.lhs_sample(specs, 12, seed=3) == sp.lhs_sample(specs, 12, seed=3)
    assert sp.lhs_sample(specs, 12, seed=3) != sp.lhs_sample(specs, 12, seed=4)


def test_lhs_one_sample_per_stratum():
    # LHS 的定义：n 个样本时，每一维的 n 段里各恰好一个样本
    n, d = 17, 5
    u = sp.latin_hypercube_unit(n, d, seed=0)
    for j in range(d):
        strata = np.floor(u[:, j] * n).astype(int)
        assert sorted(strata) == list(range(n))


def test_lhs_values_within_ranges():
    for logical in ALL:
        for smp in sp.lhs_sample(logical.sampled_params, 50, seed=1):
            for spec in logical.sampled_params:
                assert spec.problem(smp[spec.name]) is None


def test_lhs_categorical_is_balanced():
    # 类别参数也按 LHS 分层：20 个样本、两个类别 → 各 10 个
    smp = sp.lhs_sample(lg.PedestrianCrossing().sampled_params, 20, seed=5)
    sides = [s["side"] for s in smp]
    assert sides.count("right") == sides.count("left") == 10


def test_grid_uses_cell_midpoints():
    # 预算 9、两个连续参数 → 每维 3 个水平，取三段的中点 1/6、1/2、5/6
    specs = _specs2()
    assert sp.grid_levels(9, specs) == 3
    assert sp.grid_levels(8, specs) == 2
    grid = sp.grid_sample(specs, 3)
    assert len(grid) == 9
    assert sorted({g["a"] for g in grid}) == pytest.approx([1 / 6, 0.5, 5 / 6])
    assert sorted({g["b"] for g in grid}) == pytest.approx([10 + 10 / 6, 15.0, 20 - 10 / 6])


def test_grid_with_categorical():
    # 行人场景：6 个连续参数 + side 两类。预算 200 → m=2（2^6 × 2 = 128 ≤ 200 < 3^6 × 2）
    specs = lg.PedestrianCrossing().sampled_params
    assert sp.grid_levels(200, specs) == 2
    assert len(sp.grid_sample(specs, 2)) == 128


def test_coverage_hand_example():
    # 每维分 2 段。样本 (0.1, 11)、(0.9, 12)：
    #   a 落在第 0、1 段 → 100%；b 两个都在第 0 段 → 50%
    #   a×b 的 2×2 格子里有 (0,0)、(1,0) 两格 → 50%
    specs = _specs2()
    cov = sp.coverage([{"a": 0.1, "b": 11.0}, {"a": 0.9, "b": 12.0}], specs, k=2)
    assert cov.per_param == {"a": 1.0, "b": 0.5}
    assert cov.pairwise == {("a", "b"): 0.5}
    # 端点值 high 归到最后一段
    assert sp.bin_index(specs[0], 1.0, 4) == 3
    assert sp.bin_index(specs[0], 0.0, 4) == 0


def test_lhs_beats_grid_on_marginal_coverage_with_small_budget():
    # 64 个样本的预算：6 维网格每维只有 2 个水平（单参数覆盖 2/5 = 40%），LHS 每维铺满 5 段
    specs = lg.LeadBrake().sampled_params
    grid_cov = sp.coverage(sp.grid_sample(specs, sp.grid_levels(64, specs)), specs, k=5)
    lhs_cov = sp.coverage(sp.lhs_sample(specs, 64, seed=0), specs, k=5)
    assert grid_cov.mean_per_param == pytest.approx(0.4)
    assert lhs_cov.mean_per_param == pytest.approx(1.0)


def test_sampling_filters_invalid_and_reports():
    res = sp.sample_scenarios(lg.LeadBrake(), "lhs", 40, seed=2)
    assert len(res.kept) + len(res.rejected) == 40
    assert all(issues for _, issues in res.rejected)   # 每个被丢弃的组合都带着原因
    for params in res.kept:
        assert lg.LeadBrake().is_valid(params)
        assert params["duration_s"] == 10.0                     # 不采样的参数取默认值
        assert params["ego_speed_mps"] == round(params["ego_speed_mps"], 3)
    assert sum(res.rejected_by_code.values()) >= len(res.rejected)


# --------------------------------------------------------------------------
# 合理性检查
# --------------------------------------------------------------------------
@pytest.mark.parametrize("logical", ALL, ids=lambda l: l.name)
def test_defaults_are_valid_without_network(logical):
    assert logical.check() == []


def test_check_rejects_driving_off_road():
    # 自车从 s=100 出发、14 m/s 开 10 s，远远超出道路 10（120.4 m）
    issues = lg.LeadBrake().check({"ego_speed_mps": 14.0}, lg.Site(10, -1, 100.0))
    assert "off_road" in {i.code for i in issues}


def test_check_rejects_out_of_range_and_negative_gap():
    issues = lg.LeadBrake().check({"initial_gap_m": -5.0})
    assert [i.code for i in issues] == ["out_of_range"]
    assert issues[0].level == "error"


def test_check_rejects_trigger_true_at_start():
    # SR 的条件电平触发：制动阈值 ≥ 初始间距时自车第一帧就刹车
    codes = {i.code for i in lg.LeadBrake().check({"initial_gap_m": 20.0, "ego_brake_gap_m": 25.0})}
    assert "trigger_at_start" in codes


def test_check_rejects_bad_site():
    assert {i.code for i in lg.CutIn().check(site=lg.Site(10, -3, 10.0))} == {"not_driving_lane"}
    assert {i.code for i in lg.CutIn().check(site=lg.Site(10, -1, 500.0))} == {"s_out_of_road"}
    assert {i.code for i in lg.LeadBrake().check(site=lg.Site(10, 0, 10.0))} == {"bad_lane"}


def test_check_cut_in_logic():
    cut = lg.CutIn()
    # 只快 2 m/s、从后方 3 m 出发、要领先 16 m：10 s 内追不到
    assert {i.code for i in cut.check({"ego_speed_mps": 9.0, "cutter_delta_speed_mps": 2.0,
                                       "cutter_start_ahead_m": -3.0, "cut_in_gap_m": 16.0})} == {"trigger_infeasible"}
    # 切入车 8.33 + 2 = 10.33 m/s，反应阈值 = 10.33 − 6 × 1.0 = 4.33 m/s；最终速度 8.33 − 0.5 = 7.83 → 永远到不了阈值
    assert "reaction_never_fires" in {i.code for i in cut.check(
        {"cutter_delta_speed_mps": 2.0, "cutter_final_rel_mps": -0.5, "cutter_decel_mps2": 6.0, "ego_reaction_s": 1.0})}
    p = cut.defaults()
    assert lg.CutIn.cutter_speed_mps(p) == pytest.approx(8.33 + 2.78)
    assert lg.CutIn.cutter_final_speed_mps(p) == pytest.approx(8.33 - 3.33)
    assert lg.CutIn.ego_reaction_speed_mps(p) == pytest.approx(11.11 - 4.0 * 0.5)


def test_check_pedestrian_logic():
    codes = {i.code for i in lg.PedestrianCrossing().check({"ego_brake_distance_m": 20.0, "trigger_distance_m": 18.0})}
    assert "brake_before_trigger" in codes


def test_check_warns_on_predicted_collision():
    # 自车几乎不刹（阈值很小）→ 追尾
    issues = lg.LeadBrake().check({"ego_brake_gap_m": 10.0, "ego_decel_mps2": 3.0, "ego_speed_mps": 12.0,
                                   "initial_gap_m": 20.0, "lead_decel_mps2": 8.0})
    assert "collision_predicted" in {i.code for i in issues if i.level == "warning"}


def test_unknown_param_name_raises():
    with pytest.raises(KeyError):
        lg.LeadBrake().complete({"ego_sped_mps": 8.0})


# --------------------------------------------------------------------------
# 预测（直路，手算）
# --------------------------------------------------------------------------
def test_lead_brake_prediction_hand_computed():
    # 直路（没给路网）：前车 2 s 后的第一步开始刹车，8.33 / 4 = 2.08 s 后停下，刹车距离 8.33² / 8 = 8.67 m
    p = {"ego_speed_mps": 8.33, "initial_gap_m": 25.0, "brake_time_s": 2.0, "lead_decel_mps2": 4.0,
         "ego_brake_gap_m": 18.0, "ego_decel_mps2": 5.0}
    pred = lg.LeadBrake().predict(p)
    ev = pred.events
    assert ev["lead_brake_start"] == pytest.approx(2.05)
    assert ev["lead_stop"] - ev["lead_brake_start"] == pytest.approx(8.33 / 4.0, abs=0.06)
    lead_final = pred.progress_m["lead"][-1]
    lead_brake_start_pos = 25.0 + 8.33 * (ev["lead_brake_start"] - 0.05)
    assert lead_final - lead_brake_start_pos == pytest.approx(8.33 ** 2 / 8.0, abs=0.5)
    # 自车在中心距第一次 < 18 m 时开始刹车
    assert ev["ego_brake_distance_m"] < 18.0
    assert not pred.collision


def test_cut_in_prediction_on_straight_road():
    # 不是内置道路（道路 99）→ 按直路粗算。领先量从 3 m 以 11.11 − 8.33 = 2.78 m/s 增长，
    # 到 12 m 用时 9 / 2.78 = 3.24 s，这时切入车开始横移（cut_in_gap_m 的定义）。
    # 预测按 0.05 s 一步、用上一步的状态判断（与 SR 一样晚一步）：触发晚一步、开始横移再晚一步；
    # 另外"开始横移"按横向进度 3% 判断，比弦的起点再晚约 0.06 s。容差取四步
    site = lg.Site(99, -1, 8.0)
    issues = lg.CutIn().check(site=site)
    assert [i.code for i in issues] == ["unchecked_site"]
    pred = lg.CutIn().predict(site=site)
    assert pred.events["lane_change_start"] == pytest.approx(9.0 / 2.78, abs=4 * lg.PREDICT_DT_S)
    assert pred.events["gap_at_lane_change_start_m"] == pytest.approx(12.0, abs=0.4)
    lat = pred.lateral_m["cutter"]
    assert lat[0] == pytest.approx(-3.5) and lat[-1] == pytest.approx(0.0, abs=1e-3)
    # 直路上弧长 = s 差：触发阈值 = 12 − 横移前切入车走 5 m 期间领先量的增长 2.78 × 5 / 11.11
    xv = lg.CutIn().derived(site=site)
    assert xv["trigger_ds_m"] == pytest.approx(12.0 - 2.78 * lg.SR_LANE_CHANGE_START_M / 11.11, abs=0.05)
    assert xv["geometry_source"] == "straight_assumption"


# --------------------------------------------------------------------------
# 生成的 xosc
# --------------------------------------------------------------------------
@pytest.mark.parametrize("logical", ALL, ids=lambda l: l.name)
def test_xosc_structure(logical):
    root = _root(logical)
    header = root.find("FileHeader")
    assert (header.get("revMajor"), header.get("revMinor")) == ("1", "0")
    names = [o.get("name") for o in root.find("Entities").findall("ScenarioObject")]
    assert names == ["hero", *logical.roles]
    hero_props = {p.get("name"): p.get("value") for p in root.find("Entities")[0].iter("Property")}
    assert hero_props["type"] == "ego_vehicle"
    # 所有 LanePosition 的 offset 都是 0（SR 的 offset 符号与标准相反）
    offsets = [float(lp.get("offset")) for lp in root.iter("LanePosition")]
    assert offsets and all(o == 0.0 for o in offsets)
    # 结束条件在 Act 下；Storyboard 的 StopTrigger 为空
    sb = root.find("Storyboard")
    sb_stop = sb.find("StopTrigger")
    assert sb_stop is None or sb_stop.find("ConditionGroup") is None
    acts = list(root.iter("Act"))
    assert len(acts) == 1
    stop_cond = acts[0].find("StopTrigger").find(".//SimulationTimeCondition")
    assert float(stop_cond.get("value")) == logical.defaults()["duration_s"]
    # 控制器属性没有 $参数，也没有 ParameterDeclaration
    for ctrl in root.iter("Controller"):
        for prop in ctrl.iter("Property"):
            assert not prop.get("value").startswith("$")
    assert "$" not in logical.to_xml()
    # SR 把 delay 放在条件判断之前（不是标准语义），生成器不用 delay
    assert all(float(c.get("delay")) == 0.0 for c in root.iter("Condition"))
    # 事件里的速度动作保持到场景结束，免得事件做完 Act 提前收场
    for ev in root.iter("Event"):
        for dyn in ev.iter("SpeedActionDynamics"):
            assert float(dyn.get("value")) == logical.defaults()["duration_s"]


def test_xosc_contains_parameter_values():
    def hero_init_speed(root):
        for private in root.iter("Private"):
            if private.get("entityRef") == "hero":
                return float(private.find(".//AbsoluteTargetSpeed").get("value"))

    assert hero_init_speed(_root(lg.LeadBrake(), {"ego_speed_mps": 8.33})) == 8.33
    assert hero_init_speed(_root(lg.LeadBrake(), {"ego_speed_mps": 11.5})) == 11.5
    # initial_gap_m 是沿自车车道（-1，t = −1.75 m）的弧长。道路 10 的 s 0–62.5 是曲率
    # κ = 0.025373 的左转弧，车道上 1 m 对应 1 / (1 + κ·1.75) m 的 s：30 m → Δs = 28.7246
    root = _root(lg.LeadBrake(), {"initial_gap_m": 30.0})
    s_values = [float(lp.get("s")) for lp in root.iter("LanePosition")]
    assert s_values == pytest.approx([10.0, 10.0 + 30.0 / (1 + 0.02537264572569779 * 1.75)], abs=1e-4)
    # 控制器 max_deceleration 写字面值
    decels = [p.get("value") for p in root.iter("Property") if p.get("name") == "max_deceleration"]
    assert decels == ["5.0", "4.0"]


def test_xosc_site_and_direction():
    # 逆 s 方向行驶的车道（+1，t = +1.75 m）：前车的 s 比自车小，且跨越两段圆弧的分界。
    # 道路 1：s ∈ [45.32, 77.54] 曲率 0.027560，s ∈ [77.54, 110.72] 曲率 0.020544（都是左转）。
    # 左侧车道在左转弧的内侧，车道比参考线短：1 m 的 s 只有 (1 − κ·1.75) m 车道长度。
    #   从 s = 80 往回到 77.5424：Δs = 2.4576，车道弧长 2.4576 × (1 − 0.020544·1.75) = 2.3693
    #   剩下 25 − 2.3693 = 22.6307 m 在前一段：Δs = 22.6307 / (1 − 0.027560·1.75) = 23.7775
    #   前车 s = 77.5424 − 23.7775 = 53.7649
    root = _root(lg.LeadBrake(), site=lg.Site(1, 1, 80.0))
    lps = list(root.iter("LanePosition"))
    assert [lp.get("roadId") for lp in lps] == ["1", "1"]
    first = (80.0 - 77.54236955669074) * (1 - 0.020544342152362866 * 1.75)
    expected = 77.54236955669074 - (25.0 - first) / (1 - 0.027559963137838032 * 1.75)
    assert [float(lp.get("s")) for lp in lps] == pytest.approx([80.0, expected], abs=1e-4)
    assert expected == pytest.approx(53.7649, abs=1e-4)


def test_cut_in_lane_change_form():
    root = _root(lg.CutIn())
    lca = root.find(".//LaneChangeAction")
    dyn = lca.find("LaneChangeActionDynamics")
    assert dyn.get("dynamicsDimension") == "distance"       # SR 只支持按距离
    assert float(dyn.get("value")) == 20.0
    target = lca.find("LaneChangeTarget/RelativeTargetLane")  # SR 只支持相对目标车道
    assert target.get("value") == "1"                        # 从右侧（-2）向左切入 -1
    assert root.find(".//AbsoluteTargetLane") is None
    # 切入车开始位置在相邻车道 -2
    lanes = [lp.get("laneId") for lp in root.iter("LanePosition")]
    assert lanes == ["-1", "-2"]
    # 反应时间换算成速度阈值：11.11 − 4 × 0.5 = 9.11
    speed_cond = root.find(".//SpeedCondition")
    assert float(speed_cond.get("value")) == pytest.approx(9.11)


def test_pedestrian_start_on_curb_lane():
    right = _root(lg.PedestrianCrossing(), {"side": "right"})
    left = _root(lg.PedestrianCrossing(), {"side": "left"})
    walker_lane = lambda r: [lp.get("laneId") for lp in r.iter("LanePosition")][1]
    assert walker_lane(right) == "-3" and walker_lane(left) == "3"
    orient = right.find(".//LanePosition/Orientation")
    assert orient.get("type") == "relative" and float(orient.get("h")) == pytest.approx(math.pi / 2, abs=1e-4)


def test_lane_arc_and_inverse_on_builtin_road():
    geom, issues = lg.resolve_site(lg.Site(10, -1, 10.0))
    assert issues == [] and geom.geometry_source == "builtin_town10"
    k = 0.02537264572569779
    # 弧段内：-1 车道在左转弧外侧，比参考线长 (1 + κ·1.75) 倍
    assert geom.lane_arc(10.0, 40.0, -1.75) == pytest.approx(30.0 * (1 + k * 1.75))
    # 跨越弧/直线分界（62.506 m）：弧段部分乘系数，直线部分不乘
    boundary = 62.50630053159344
    assert geom.lane_arc(50.0, 80.0, -1.75) == pytest.approx((boundary - 50.0) * (1 + k * 1.75) + (80.0 - boundary))
    assert geom.lane_arc(80.0, 50.0, -1.75) == pytest.approx(-geom.lane_arc(50.0, 80.0, -1.75))
    # 反函数
    for d in (5.0, 40.0, 70.0, -5.0):
        assert geom.lane_arc(10.0, geom.s_from_arc(10.0, d, -1.75), -1.75) == pytest.approx(d, abs=1e-8)


def test_builtin_geometry_matches_opendrive_parser():
    # 内置几何构造的 Road 与 scenarios.opendrive 的车道计算一致：-1/-3 车道中心 t = −1.75 / −8.0
    road = lg.builtin_town10_road(10)
    assert road.lane_center_t(-1, 30.0) == pytest.approx(-1.75)
    assert road.lane_center_t(-3, 30.0) == pytest.approx(-8.0)
    assert road.driving_lane_ids() == [-1, -2, 1, 2]
    assert road.length == pytest.approx(lg.TOWN10_ROAD_LENGTHS_M[10])
    assert lg.builtin_town10_road(42) is None


def test_derived_values_in_sidecar():
    d = lg.PedestrianCrossing().derived()
    assert d["geometry_source"] == "builtin_town10"
    assert d["walker_lane_id"] == -3
    # 行人横穿线在自车前方 45 m 弧长：前 22.5 m 在弧上（s 40 → 62.506），其余在直线上
    boundary = 62.50630053159344
    on_arc = (boundary - 40.0) * (1 + 0.02537264572569779 * 1.75)
    assert d["walker_s_m"] == pytest.approx(boundary + (45.0 - on_arc), abs=1e-4)


def test_generation_is_deterministic():
    assert lg.LeadBrake().to_xml() == lg.LeadBrake().to_xml()


@pytest.mark.parametrize("logical", ALL, ids=lambda l: l.name)
def test_examples_are_up_to_date(logical):
    # scenarios/examples/ 里的文件应与当前生成器的默认输出一致（改了生成器要重新生成例子）
    path = EXAMPLES / f"{logical.name}.xosc"
    assert path.read_text(encoding="utf-8") == logical.to_xml()


@pytest.mark.skipif(not SR_XSD.is_file(), reason="没有 ~/carla/scenario_runner")
@pytest.mark.parametrize("logical", ALL, ids=lambda l: l.name)
def test_xosc_validates_against_sr_schema(logical, tmp_path):
    xmlschema = pytest.importorskip("xmlschema")
    schema = xmlschema.XMLSchema(str(SR_XSD))
    for i, params in enumerate([logical.defaults()] + sp.sample_scenarios(logical, "lhs", 10, seed=0).kept):
        path = logical.write(tmp_path / f"{i}.xosc", params)
        errors = list(schema.iter_errors(str(path)))
        assert errors == [], errors[:1]


# --------------------------------------------------------------------------
# 一致性检查：合成数据
# --------------------------------------------------------------------------
DT = 0.05


def _record(i, ego_x, objects):
    """沿 CARLA 世界 +x 的直路，自车朝向 0（自车坐标与世界坐标只差平移）。

    objects：[(role, 世界 x, 世界 y（CARLA 左手，y 向右）, 长, 宽)]
    目标中心的右手自车坐标 = (x − ego_x, −(y − 0), 0)。
    """
    m = np.eye(4)
    m[0, 3] = ego_x
    labels = []
    for role, x, y, length, width in objects:
        c = [x - ego_x, -y, 0.8]
        labels.append({"role": role, "box3d": {"center": c, "size": [length, width, 1.5]},
                       "distance": math.hypot(c[0], c[1])})
    return {"frame": i, "time_s": i * DT, "ego_world": m.tolist(), "labels": labels,
            "scenario_status": "RUNNING"}


def _meta(name, params, end_frame):
    return {"fixed_delta_s": DT, "scenario": {"name": name, "params": params, "end_frame": end_frame,
                                              "end_reason": "scenario_finished"}}


def _decel_pos(t, x0, v0, t_brake, a):
    """t_brake 前匀速 v0，之后以 a（m/s²）匀减速到停的位置。"""
    tau = np.clip(t - t_brake, 0.0, v0 / a)
    return x0 + v0 * np.minimum(t, t_brake) + v0 * tau - 0.5 * a * tau ** 2


def _rows_by_name(rows):
    return {r.quantity: r for r in rows}


def test_conformance_lead_brake_exact_values():
    # 场景时间 T = time_s + 0.05。前车 T=2.0 起以恰好 4 m/s² 刹停；自车 T=4.0 起以 5 m/s² 刹停
    params = {"ego_speed_mps": 8.0, "initial_gap_m": 25.0, "brake_time_s": 2.0, "lead_decel_mps2": 4.0,
              "ego_brake_gap_m": 18.0, "ego_decel_mps2": 5.0, "duration_s": 10.0}
    n = 200
    T = np.arange(n) * DT + DT
    ego_x = _decel_pos(T, 0.0, 8.0, 4.0, 5.0)
    lead_x = _decel_pos(T, 25.0, 8.0, 2.0, 4.0)
    records = [_record(i, ego_x[i], [("lead", lead_x[i], 0.0, 4.8, 2.1)]) for i in range(n)]
    rows = _rows_by_name(cf.check_conformance(_meta("lead_brake", params, n - 1), records, ego_size_m=(4.9, 2.1)))
    assert rows["前车平均减速度"].measured == pytest.approx(4.0, abs=1e-6)
    assert rows["自车平均减速度"].measured == pytest.approx(5.0, abs=1e-6)
    assert rows["前车制动开始时刻"].measured == pytest.approx(2.0, abs=1e-6)
    assert rows["前车制动开始时刻"].rel_dev == pytest.approx(0.0, abs=1e-6)
    assert rows["自车巡航速度"].measured == pytest.approx(8.0)
    assert rows["初始纵向间距"].measured == pytest.approx(25.0)
    # 自车 T=4.0 开始刹车时：前车已刹停在 25 + 16 + 8²/8 = 49，自车在 32 → 中心距 17
    assert rows["自车开始制动时的中心距"].measured == pytest.approx(17.0, abs=1e-6)
    # 最终：自车停在 32 + 64/10 = 38.4，中心距 49 − 38.4 = 10.6，净距 10.6 − (4.9 + 4.8)/2 = 5.75
    assert rows["最小中心距（自车–lead）"].measured == pytest.approx(10.6, abs=1e-6)
    assert rows["最小近似净距（自车–lead）"].measured == pytest.approx(5.75, abs=1e-6)
    assert rows["疑似碰撞（自车–lead）"].measured is False
    assert rows["场景结束时刻"].measured == pytest.approx(10.0)


def test_conformance_pedestrian_exact_values():
    # 行人在前方 40 m、右侧 6.25 m（CARLA y = +6.25），T=2.0 起以 1.5 m/s 向左横穿；自车静止不动
    params = {"ego_speed_mps": 8.33, "walker_ahead_m": 40.0, "walker_speed_mps": 1.5, "duration_s": 10.0}
    n = 200
    T = np.arange(n) * DT + DT
    walker_y = 6.25 - 1.5 * np.clip(T - 2.0, 0.0, None)
    records = [_record(i, 0.0, [("walker", 40.0, walker_y[i], 0.5, 0.5)]) for i in range(n)]
    rows = _rows_by_name(cf.check_conformance(_meta("pedestrian_crossing", params, n - 1), records))
    assert rows["行人横穿速度"].measured == pytest.approx(1.5, abs=1e-9)
    assert rows["行人初始纵向距离"].measured == pytest.approx(40.0)
    assert rows["行人起步时刻"].measured == pytest.approx(2.0, abs=DT + 1e-9)
    assert rows["疑似碰撞（自车–walker）"].measured is False


def test_conformance_detects_collision():
    # 目标中心在自车正前方 3 m：轴对齐框重叠
    records = [_record(i, 0.0, [("lead", 3.0, 0.0, 4.8, 2.1)]) for i in range(5)]
    rows = _rows_by_name(cf.check_conformance({"fixed_delta_s": DT, "scenario": {"name": None}}, records))
    assert rows["疑似碰撞（自车–lead）"].measured is True


def test_conformance_marks_not_applicable():
    # 切入车直到 T = 9.5 s 才开始减速、场景 10 s 结束：最终速度量不到 → 不适用，而不是 −13% 之类的偏差
    params = {"ego_speed_mps": 8.0, "cutter_delta_speed_mps": 3.0, "cutter_start_ahead_m": 3.0, "cut_in_gap_m": 12.0,
              "lane_change_distance_m": 20.0, "cutter_final_rel_mps": -3.0, "cutter_decel_mps2": 4.0,
              "ego_reaction_s": 0.5, "ego_decel_mps2": 5.0, "duration_s": 10.0}
    n = 200
    T = np.arange(n) * DT + DT
    ego_x = 8.0 * T
    cut_x = _decel_pos(T, 3.0, 11.0, 9.5, 4.0)
    # 切入车在 T = 3–5 s 之间从右侧 3.5 m 线性移到自车车道（CARLA y 向右为正）
    cut_y = 3.5 * np.clip((5.0 - T) / 2.0, 0.0, 1.0)
    records = [_record(i, ego_x[i], [("cutter", cut_x[i], cut_y[i], 4.8, 2.1)]) for i in range(n)]
    rows = _rows_by_name(cf.check_conformance(_meta("cut_in", params, n - 1), records,
                                              site=lg.Site(99, -1, 8.0)))
    final = rows["切入车最终速度"]
    assert not final.applicable and final.rel_dev is None
    assert "不适用" in cf.format_table([final])
    # 横向：起点 −3.5 m（右侧），T = 3–5 s 线性横移。横向进度 3% 在 T = 3 + 0.03 × 2 = 3.06 s，
    # 97% 在 4.94 s；这段的纵向距离 = 11 m/s × 1.88 s = 20.68 m
    assert rows["切入车初始横向位置"].measured == pytest.approx(-3.5)
    # 第 0 帧（T = 0.05 s）领先量已是 3 + 3 × 0.05 = 3.15 m；外推回场景时间 0 正好是设定的 3 m
    assert rows["切入车初始领先量"].measured == pytest.approx(3.0, abs=1e-9)
    assert rows["变道开始时刻"].measured == pytest.approx(3.06, abs=1e-6)
    assert rows["变道结束时刻"].measured == pytest.approx(4.94, abs=1e-6)
    assert rows["变道纵向距离"].measured == pytest.approx(11.0 * 1.88, abs=1e-6)
    assert rows["变道纵向距离"].source == "nominal"
    # 变道开始时（T = 3.06）的纵向间距：切入车 3 + 11 × 3.06 = 36.66，自车 8 × 3.06 = 24.48 → 12.18 m
    assert rows["变道开始时的纵向间距"].measured == pytest.approx(36.66 - 24.48, abs=1e-6)


def test_time_row_without_relative_deviation_near_start():
    # 0.40 s 对 0.15 s：相对偏差 −62% 没有意义，只给绝对偏差 −0.25 s
    row = cf._time_row("行人起步时刻", 0.40, 0.15)
    assert row.rel_dev is None and row.abs_dev == pytest.approx(-0.25)
    assert cf._time_row("x", 2.0, 2.5).rel_dev == pytest.approx(0.25)


def test_path_projection_survives_stop_jitter():
    # 自车沿 +x 开到 30 m 后停下，停车后位置有毫米级来回抖动；前方 46 m、右侧 6 m 的点
    # 应投影到弧长 46、横向 −6（直线延长），不能被抖动的末段带偏
    path = [[x, 0.0] for x in np.arange(0, 30.5, 0.4)]
    rng = np.random.default_rng(0)
    path += [[30.0 + 0.002 * rng.standard_normal(), 0.002 * rng.standard_normal()] for _ in range(80)]
    coord, off = cf.project_onto_path(np.array(path), np.array([[46.0, -6.0]]))
    assert coord[0] == pytest.approx(46.0, abs=0.05)
    assert off[0] == pytest.approx(-6.0, abs=0.05)


def test_fit_deceleration_ignores_transients():
    # 中段 4 m/s² 匀减速；开头加一段平缓过渡、末尾加一段低速蠕动，拟合只看 10%–90% 区间
    t = np.arange(0, 6, DT)
    v = np.clip(10.0 - 4.0 * (t - 1.0), 0.0, 10.0)
    v[(t > 1.0) & (t < 1.2)] = 9.9          # 过渡段（仍在 90% 以上，被排除）
    v[v < 0.5] = 0.5                         # 末尾蠕动（低于 10%，被排除）
    fit = cf.fit_deceleration(t, v, 10.0, 0.0)
    assert fit.decel_mps2 == pytest.approx(4.0)
    assert fit.onset_s == pytest.approx(1.0)


def test_signed_offset_from_curved_path():
    # 半径 40 m 的左转圆弧路径（逆时针）。圆心一侧（左）半径 36 的点偏移 +4，外侧半径 44 的点偏移 −4
    ang = np.radians(np.arange(-90, 0, 0.5))
    path = np.stack([40 * np.cos(ang), 40 + 40 * np.sin(ang)], axis=1)
    probe = np.radians(-45)
    inner = [36 * math.cos(probe), 40 + 36 * math.sin(probe)]
    outer = [44 * math.cos(probe), 40 + 44 * math.sin(probe)]
    off = cf.signed_offset_from_path(path, np.array([inner, outer]))
    assert off == pytest.approx([4.0, -4.0], abs=0.01)
    # 路径末端之外的点：沿最后一段延长线计算
    off_far = cf.signed_offset_from_path(np.array([[0, 0], [10, 0]]), np.array([[30.0, 2.0]]))
    assert off_far == pytest.approx([2.0])
    # 弧长坐标：圆弧上 45° 处的点，弧长 = 40 × π/4（重采样到 1 m 后弦长略短，容差 0.01）
    coord, _ = cf.project_onto_path(path, np.array([inner]))
    assert coord[0] == pytest.approx(40 * math.pi / 4, abs=0.05)


def test_format_table_aligns_columns():
    rows = [cf.Row("前车平均减速度", "m/s^2", 4.0, 4.15), cf.Row("疑似碰撞", "", None, False, "")]
    assert rows[0].abs_dev == pytest.approx(0.15)
    text = cf.format_table(rows)
    lines = text.splitlines()
    assert lines[0].startswith("量")
    assert "+3.8%" in text and "否" in text
    # 第二列（单位）在表头和数据行里的显示起点相同（中文按两格算）
    start = lambda line, text: cf._disp_width(line[:line.index(text)])
    assert start(lines[0], "单位") == start(lines[2], "m/s^2")
