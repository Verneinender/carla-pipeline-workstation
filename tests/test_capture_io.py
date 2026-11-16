"""配置、天气、数据读写、两段数据比较的单元测试。都不需要启动 CARLA 服务器。"""
import os

import numpy as np
import pytest

from capture.classes import TAG_NAMES
from capture.compare import compare_sequences, depth_difference, image_difference, label_difference
from capture.config import CaptureConfig, ConfigError, config_from_dict, load_config
from capture.dataset import SequenceReader, SequenceWriter
from capture.decode import decode_depth

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


# ---------------------------------------------------------------- 配置 ----
def test_defaults_and_derived_quantities():
    cfg = config_from_dict({})
    assert cfg.fixed_delta_s == pytest.approx(0.05)       # 20 fps → 每步 0.05 秒
    assert cfg.num_frames == 200                          # 10 秒 × 20 fps
    assert cfg.warmup_frames == 40                        # 2 秒 × 20 fps


def test_nested_fields_are_merged_with_defaults():
    cfg = config_from_dict({"camera": {"width": 640, "mount": {"z": 1.8}}, "fps": 10})
    assert cfg.camera.width == 640
    assert cfg.camera.height == 720                       # 没写的字段保持默认
    assert cfg.camera.mount.z == 1.8
    assert cfg.camera.mount.x == 1.5                      # 只改了 z，前向偏移保持相机的默认值 1.5 m
    assert cfg.num_frames == 100


def test_unknown_field_is_an_error_not_a_silent_default():
    # 把 walkers 错写成 walker：应该报错并指出位置，而不是悄悄用默认的 40 个行人
    with pytest.raises(ConfigError, match="traffic"):
        config_from_dict({"traffic": {"walker": 10}})
    with pytest.raises(ConfigError, match="未知字段"):
        config_from_dict({"sede": 3})


def test_invalid_values_are_rejected():
    with pytest.raises(ConfigError, match="fps"):
        config_from_dict({"fps": 0})
    with pytest.raises(ConfigError, match="fov"):
        config_from_dict({"camera": {"fov_deg": 180.0}})


def test_shipped_config_files_load():
    names = sorted(n for n in os.listdir(CONFIG_DIR) if n.endswith(".yaml"))
    assert names, "configs/ 目录下应该有配置文件"
    for n in names:
        load_config(os.path.join(CONFIG_DIR, n))          # 每个配置文件（含场景配置）都要能读
    # 下面只检查随机交通的天气配置组；scenario_*.yaml 的交通来自 .xosc，不属于这一组
    configs = [load_config(os.path.join(CONFIG_DIR, n)) for n in names if not n.startswith("scenario_")]
    # 三个配置只差天气：种子和交通相同，才能保证"同一段交通、不同外观"
    assert len({(c.seed, c.map, c.traffic.vehicles, c.traffic.walkers, c.fps) for c in configs}) == 1
    assert len({c.weather.preset for c in configs}) > 1


def test_config_roundtrips_through_dict():
    cfg = config_from_dict({"seed": 7, "weather": {"preset": "ClearNight", "overrides": {"fog_density": 40.0}}})
    assert config_from_dict(cfg.to_dict()) == cfg         # 存进 meta.json 再读出来，得到同一份配置


# ---------------------------------------------------------------- 天气 ----
def test_weather_preset_and_overrides():
    carla = pytest.importorskip("carla")
    from capture.weather import make_weather, weather_to_dict
    night = make_weather("ClearNight", {"fog_density": 40.0})
    assert night.sun_altitude_angle < 0                   # 夜晚：太阳在地平线以下
    assert weather_to_dict(night)["fog_density"] == 40.0
    # 覆盖项不能污染全局预设，否则后面用到 ClearNight 的地方都会带上雾
    assert carla.WeatherParameters.ClearNight.fog_density != 40.0
    with pytest.raises(ValueError, match="预设"):
        make_weather("SunnyDay", {})
    with pytest.raises(ValueError, match="参数"):
        make_weather("ClearNoon", {"fog": 10})


# ------------------------------------------------------------ 数据读写 ----
def _fake_frame(rng, h=6, w=8):
    """造一帧随机数据，覆盖所有字节取值，专门用来暴露通道顺序或数据类型的错误。"""
    rgb = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    depth = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    inst = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    for image in (rgb, depth, inst):
        image[..., 3] = 255
    lidar = dict(xyz=rng.normal(size=(50, 3)).astype(np.float32),
                 actor_id=rng.integers(0, 500, 50).astype(np.uint32),
                 tag=rng.integers(0, 29, 50).astype(np.uint8),
                 cos=rng.random(50).astype(np.float32))
    record = dict(frame=0, sim_time=1.25, ego_world=np.eye(4).tolist(), camera_world=np.eye(4).tolist(),
                  scenario_status=None,
                  labels=[dict(id=7, track_id=1, role=None, category="car", visible_px=120,
                               box3d=dict(center=[20.0, -3.0, 0.5], size=[4.6, 2.0, 1.5], yaw=0.1))])
    return rgb, depth, inst, lidar, record


def _write_sequence(root, seed, n=3, shift_ego=0.0, shift_object=0.0, noise=0):
    rng = np.random.default_rng(seed)
    writer = SequenceWriter(str(root))
    writer.write_meta(dict(config={}, camera=dict(intrinsics=np.eye(3).tolist())))
    for i in range(n):
        rgb, depth, inst, lidar, record = _fake_frame(rng)
        if noise:
            rgb = rgb.copy()
            rgb[0, 0, 0] = (int(rgb[0, 0, 0]) + noise) % 256
        record["ego_world"][0][3] = 100.0 + shift_ego
        record["labels"][0]["box3d"]["center"][0] += shift_object
        writer.write_frame(i, rgb, depth, inst, record, lidar)


def test_write_then_read_is_lossless(tmp_path):
    rng = np.random.default_rng(0)
    rgb, depth, inst, lidar, record = _fake_frame(rng)
    writer = SequenceWriter(str(tmp_path))
    writer.write_meta(dict(config={"seed": 0}, camera=dict(intrinsics=np.eye(3).tolist())))
    writer.write_frame(0, rgb, depth, inst, record, lidar)

    reader = SequenceReader(str(tmp_path))
    assert len(reader) == 1
    frame = reader.load_frame(0)
    # 图像：逐字节相同
    assert np.array_equal(frame.rgb, rgb[..., :3])
    assert np.array_equal(reader.load_raw("depth", 0), depth[..., :3])
    # 解码后的数值：与直接对原始数组解码的结果相同
    assert np.array_equal(frame.depth_m, decode_depth(depth))
    assert np.array_equal(frame.semantic, inst[..., 2])
    assert np.array_equal(frame.actor_id, inst[..., 1].astype(np.int32) + inst[..., 0].astype(np.int32) * 256)
    # 点云：数值和数据类型都不变
    for key, value in lidar.items():
        assert np.array_equal(frame.lidar[key], value) and frame.lidar[key].dtype == value.dtype
    assert frame.record == record and frame.labels[0]["id"] == 7


def test_reader_rejects_unknown_format_version(tmp_path):
    SequenceWriter(str(tmp_path)).write_meta({})
    path = os.path.join(str(tmp_path), "meta.json")
    with open(path, encoding="utf-8") as f:
        text = f.read().replace('"format_version": 2', '"format_version": 99')
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    with pytest.raises(ValueError, match="格式版本"):
        SequenceReader(str(tmp_path))


# ---------------------------------------------------------------- 比较 ----
def test_image_difference_handles_uint8_wraparound():
    a = np.full((2, 2, 3), 3, np.uint8)
    b = np.full((2, 2, 3), 5, np.uint8)
    d = image_difference(a, b, threshold=2)
    assert d["mean_abs_diff"] == 2.0                      # 不是 254：uint8 相减会绕回，必须先转有符号
    assert d["share_over_threshold"] == 0.0 and d["share_identical"] == 0.0
    b[0, 0, 0] = 10
    assert image_difference(a, b, threshold=2)["share_over_threshold"] == 0.25


def test_label_difference_pairs_by_id():
    # 两次运行里 actor id 不同（1184 对 1332），但 track_id 相同
    a = [dict(id=1184, track_id=1, visible_px=100, box3d=dict(center=[10.0, 0.0, 0.0])),
         dict(id=1189, track_id=2, visible_px=50, box3d=dict(center=[20.0, 0.0, 0.0]))]
    b = [dict(id=1337, track_id=2, visible_px=47, box3d=dict(center=[20.0, 0.3, 0.0])),   # 顺序不同也要能配上
         dict(id=1332, track_id=1, visible_px=100, box3d=dict(center=[10.0, 0.0, 0.0]))]
    d = label_difference(a, b)
    assert d["same_objects"] and d["paired"] == 2
    assert d["max_center_diff_m"] == pytest.approx(0.3) and d["max_visible_px_diff"] == 3
    assert not label_difference(a, b[:1])["same_objects"]
    # 按 actor id 配对的话一对都配不上，"最大差 0"是空比较 —— 这正是第一版比较脚本的错误
    by_actor_id = label_difference(a, b, key="id")
    assert by_actor_id["paired"] == 0 and by_actor_id["max_center_diff_m"] == 0.0


def test_depth_difference_reports_where_it_differs():
    a = np.full((4, 4), 20.0, np.float32)
    b = a.copy()
    b[0, 0] += 0.005        # 5 毫米：在容差之内，不算不同
    b[1, :2] += 0.50        # 两个像素差了半米
    semantic = np.full((4, 4), 1, np.uint8)      # 道路
    semantic[1, :2] = 9                          # 这两个像素是植被
    d = depth_difference(a, b, semantic, tolerance_m=0.01)
    assert d["share_different"] == pytest.approx(2 / 16)
    assert d["different_pixels_by_tag"] == {9: 2}


def test_tag_names_match_carla_enum():
    carla = pytest.importorskip("carla")
    for name, value in carla.CityObjectLabel.names.items():
        if name in ("NONE", "Any"):
            continue
        assert TAG_NAMES[int(value)] == name


def test_identical_sequences_compare_as_identical(tmp_path):
    _write_sequence(tmp_path / "a", seed=1)
    _write_sequence(tmp_path / "b", seed=1)
    result = compare_sequences(SequenceReader(str(tmp_path / "a")), SequenceReader(str(tmp_path / "b")))
    assert result["state"]["identical"]
    assert result["images"]["rgb"]["share_identical"] == 1.0
    assert result["images"]["depth"]["share_different"] == 0.0
    assert result["images"]["semantic"]["share_identical"] == 1.0
    assert result["state"]["object_pairs_compared"] == 3      # 每帧一个目标，共 3 帧


def test_state_difference_is_detected_separately_from_image_difference(tmp_path):
    _write_sequence(tmp_path / "a", seed=1)
    # 情形一：状态相同，只有图像有一点噪声 —— 状态层仍然算一致
    _write_sequence(tmp_path / "noisy", seed=1, noise=9)
    r = compare_sequences(SequenceReader(str(tmp_path / "a")), SequenceReader(str(tmp_path / "noisy")))
    assert r["state"]["identical"] and r["images"]["rgb"]["share_identical"] < 1.0
    # 情形二：某个目标移动了 5 cm —— 状态层不一致
    _write_sequence(tmp_path / "moved", seed=1, shift_object=0.05)
    r = compare_sequences(SequenceReader(str(tmp_path / "a")), SequenceReader(str(tmp_path / "moved")))
    assert not r["state"]["identical"] and r["state"]["max_object_center_diff_m"] == pytest.approx(0.05)
    # 情形三：自车移动了 2 cm
    _write_sequence(tmp_path / "ego", seed=1, shift_ego=0.02)
    r = compare_sequences(SequenceReader(str(tmp_path / "a")), SequenceReader(str(tmp_path / "ego")))
    assert not r["state"]["identical"] and r["state"]["max_ego_position_diff_m"] == pytest.approx(0.02)
