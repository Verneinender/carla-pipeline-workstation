"""场景采集的纯 Python 部分：.xosc 解析、track_id 分配、场景配置、格式版本 2 的来回读写。

都不需要 CARLA 服务器，也不需要安装 ScenarioRunner（capture.scenario 对 srunner 是延迟导入）。
"""
import json
import os

import numpy as np
import pytest

from capture.config import ConfigError, config_from_dict
from capture.dataset import FORMAT_VERSION, SequenceReader, SequenceWriter
from capture.scenario import (ScenarioError, assign_track_ids, check_map, load_sidecar, parse_xosc_text,
                              sha256_file)

# 一个手写的最小 .xosc：故意把自车写在中间，检验 track_id 不是简单的"第几个"，
# 而是"自车 0，其余按声明顺序"。两个 LogicFile 检验"用最后一个"（与 SR 一致）。
XOSC = """<?xml version="1.0" encoding="UTF-8"?>
<OpenSCENARIO>
  <FileHeader revMajor="1" revMinor="0" date="2026-11-15T12:00:00" description="TinyTest" author="test"/>
  <RoadNetwork>
    <LogicFile filepath="Town01"/>
    <LogicFile filepath="Town10HD_Opt"/>
  </RoadNetwork>
  <Entities>
    <ScenarioObject name="lead">
      <Vehicle name="vehicle.tesla.model3" vehicleCategory="car">
        <Properties><Property name="type" value="simulation"/></Properties>
      </Vehicle>
    </ScenarioObject>
    <ScenarioObject name="hero">
      <Vehicle name="vehicle.lincoln.mkz_2020" vehicleCategory="car">
        <Properties><Property name="type" value="ego_vehicle"/></Properties>
      </Vehicle>
    </ScenarioObject>
    <ScenarioObject name="walker">
      <Pedestrian model="walker.pedestrian.0001" name="ped" mass="90" pedestrianCategory="pedestrian"/>
    </ScenarioObject>
    <ScenarioObject name="cone">
      <MiscObject name="static.prop.constructioncone" miscObjectCategory="obstacle" mass="5"/>
    </ScenarioObject>
  </Entities>
  <Storyboard>
    <Init><Actions>
      <GlobalAction><EnvironmentAction/></GlobalAction>
    </Actions></Init>
    <Story name="S"><Act name="A"/></Story>
  </Storyboard>
</OpenSCENARIO>
"""


# ------------------------------------------------------------ .xosc 解析 ----
def test_parse_entities_in_declaration_order():
    s = parse_xosc_text(XOSC)
    assert [e.name for e in s.entities] == ["lead", "hero", "walker", "cone"]
    assert [e.kind for e in s.entities] == ["vehicle", "vehicle", "pedestrian", "misc"]
    assert s.entities[2].model == "walker.pedestrian.0001"     # 行人用 model 属性（SR 的规则）
    assert s.ego.name == "hero" and s.description == "TinyTest"


def test_map_is_last_logic_file():
    assert parse_xosc_text(XOSC).map_name == "Town10HD_Opt"


def test_environment_actions_are_counted_by_location():
    s = parse_xosc_text(XOSC)
    assert s.init_environment_actions == 1 and s.story_environment_actions == 0
    in_story = XOSC.replace('<Act name="A"/>', '<Act name="A"><EnvironmentAction/></Act>')
    assert parse_xosc_text(in_story).story_environment_actions == 1


def test_namespaced_root_is_parsed():
    # 有的生成器会给根元素加命名空间，解析不能因此找不到元素
    namespaced = XOSC.replace("<OpenSCENARIO>", '<OpenSCENARIO xmlns="http://example.com/osc">')
    s = parse_xosc_text(namespaced)
    assert s.map_name == "Town10HD_Opt" and len(s.entities) == 4


def test_track_ids_ego_zero_then_declaration_order():
    # 声明顺序 lead, hero, walker, cone → hero 0，其余按顺序 1、2、3
    assert assign_track_ids(parse_xosc_text(XOSC)) == {"hero": 0, "lead": 1, "walker": 2, "cone": 3}


def test_exactly_one_ego_required():
    no_ego = XOSC.replace('value="ego_vehicle"', 'value="simulation"')
    with pytest.raises(ScenarioError, match="自车"):
        assign_track_ids(parse_xosc_text(no_ego))
    two_egos = XOSC.replace('<Property name="type" value="simulation"/>', '<Property name="type" value="ego_vehicle"/>')
    with pytest.raises(ScenarioError, match="自车"):
        assign_track_ids(parse_xosc_text(two_egos))


def test_duplicate_entity_names_rejected():
    with pytest.raises(ScenarioError, match="重复"):
        parse_xosc_text(XOSC.replace('name="cone"', 'name="lead"'))


def test_check_map():
    check_map("Town10HD_Opt", "Town10HD_Opt")
    check_map("Carla/Maps/Town10HD_Opt", "Town10HD_Opt")      # 服务器报告的长名字也能比
    with pytest.raises(ScenarioError, match="map"):
        check_map("Town01", "Town10HD_Opt")                     # 不悄悄换图，而是让用户改配置
    with pytest.raises(ScenarioError, match="OpenDRIVE"):
        check_map("Town10HD_Opt", "roads/my.xodr")
    with pytest.raises(ScenarioError, match="LogicFile"):
        check_map("Town10HD_Opt", None)


def test_sidecar_and_hash(tmp_path):
    xosc = tmp_path / "lead_brake_007.xosc"
    xosc.write_text(XOSC, encoding="utf-8")
    assert load_sidecar(str(xosc)) is None                      # 手写的场景没有旁注文件
    (tmp_path / "lead_brake_007.json").write_text(json.dumps({"name": "lead_brake", "params": {"decel": 4.0}}))
    assert load_sidecar(str(xosc)) == {"name": "lead_brake", "params": {"decel": 4.0}}
    # 已知答案：空文件的 SHA-256
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert sha256_file(str(empty)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_recorder_import_does_not_import_scenario_runner():
    # srunner 必须延迟导入：没装 SR 的机器上 import capture.recorder（随机交通采集）也要能用。
    # 在子进程里检查，避免受本进程里其他测试已导入模块的影响。
    pytest.importorskip("carla")
    import subprocess
    import sys
    code = "import sys, capture.recorder, capture.scenario; assert 'srunner' not in sys.modules"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run([sys.executable, "-c", code], check=True, cwd=root)


# ------------------------------------------------------------ 场景配置 ----
def test_scenario_config_defaults():
    cfg = config_from_dict({})
    assert cfg.scenario.xosc == "" and not cfg.scenario.enabled     # 默认走随机交通
    assert cfg.scenario.extra_frames_after_end == 0
    assert cfg.scenario.background_traffic is False
    cfg = config_from_dict({"scenario": {"xosc": "a.xosc", "extra_frames_after_end": 10}})
    assert cfg.scenario.enabled and cfg.scenario.extra_frames_after_end == 10
    assert config_from_dict(cfg.to_dict()) == cfg                    # 写进 meta.json 再读回，得到同一份配置


def test_scenario_config_errors():
    with pytest.raises(ConfigError, match="未知字段"):
        config_from_dict({"scenario": {"xsoc": "a.xosc"}})
    with pytest.raises(ConfigError, match="尚未支持"):
        config_from_dict({"scenario": {"xosc": "a.xosc", "background_traffic": True}})
    with pytest.raises(ConfigError, match="extra_frames_after_end"):
        config_from_dict({"scenario": {"extra_frames_after_end": -1}})


def test_old_meta_config_without_scenario_still_loads():
    # 版本 1 的 meta.json 里存的配置没有 scenario 字段；读回时应当用默认值（不用场景）
    cfg = config_from_dict({"seed": 3, "weather": {"preset": "ClearNoon"}})
    assert not cfg.scenario.enabled


# ------------------------------------------------------- 格式版本 2 读写 ----
def _blank_images(h=4, w=6):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 3] = 255
    return img, img.copy(), img.copy()


def test_new_fields_roundtrip(tmp_path):
    writer = SequenceWriter(str(tmp_path), with_lidar=False)
    scenario = dict(xosc="lead.xosc", xosc_sha256="ab" * 32, name="lead_brake", params={"decel": 4.0},
                    entities=[dict(role="hero", track_id=0, actor_id=301, type_id="vehicle.lincoln.mkz_2020"),
                              dict(role="lead", track_id=1, actor_id=302, type_id="vehicle.tesla.model3")],
                    end_frame=119, end_reason="scenario_finished")
    actors = [dict(track_id=0, actor_id=301, type_id="vehicle.lincoln.mkz_2020", role="hero"),
              dict(track_id=1, actor_id=302, type_id="vehicle.tesla.model3", role="lead")]
    writer.write_meta(dict(camera=dict(intrinsics=np.eye(3).tolist()), actors=actors, scenario=scenario, frames=1))
    record = dict(frame=0, time_s=0.0, ego_world=np.eye(4).tolist(), camera_world=np.eye(4).tolist(),
                  lidar_world=None, scenario_status="RUNNING",
                  labels=[dict(id=302, track_id=1, role="lead", category="car", visible_px=10,
                               box3d=dict(center=[12.0, 0.0, 0.8], size=[4.7, 2.1, 1.5], yaw=0.0))])
    writer.write_frame(0, *_blank_images(), record)

    reader = SequenceReader(str(tmp_path))
    assert reader.meta["format_version"] == FORMAT_VERSION == 2
    assert reader.meta["scenario"] == scenario and reader.meta["actors"] == actors
    frame = reader.load_frame(0)
    assert frame.record == record
    assert frame.record["scenario_status"] == "RUNNING" and frame.labels[0]["role"] == "lead"


def test_version_1_data_is_readable_with_missing_fields_as_none(tmp_path):
    # 手工造一段版本 1 的数据：没有 scenario、role、scenario_status
    writer = SequenceWriter(str(tmp_path), with_lidar=False)
    record = dict(frame=0, time_s=0.0, ego_world=np.eye(4).tolist(), camera_world=np.eye(4).tolist(),
                  labels=[dict(id=7, track_id=1, category="car", visible_px=0,
                               box3d=dict(center=[5.0, 0.0, 0.5], size=[4.0, 2.0, 1.5], yaw=0.0))])
    writer.write_frame(0, *_blank_images(), record)
    meta = dict(format_version=1, camera=dict(intrinsics=np.eye(3).tolist()),
                actors=[dict(track_id=0, actor_id=5, type_id="vehicle.tesla.model3")])
    with open(os.path.join(str(tmp_path), "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)

    reader = SequenceReader(str(tmp_path))
    assert reader.format_version == 1                         # 读的人仍能知道数据原本是哪个版本
    assert reader.meta["scenario"] is None and reader.meta["actors"][0]["role"] is None
    rec = reader.load_record(0)
    assert rec["scenario_status"] is None and rec["labels"][0]["role"] is None
    assert rec["labels"][0]["track_id"] == 1                  # 原有字段不变
