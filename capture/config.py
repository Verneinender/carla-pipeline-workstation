"""采集配置：用一个 YAML 文件完整描述"一次采集"。

为什么要有配置文件：
  可复现的前提是"输入被完整记录"。如果地图、种子、交通量、相机参数、天气散落在
  命令行参数和代码默认值里，过一个月就没人说得清某段数据是怎么来的。
  把它们集中在一个文件里，并把这个文件原样存进数据的 meta.json，数据就能自己说明来历。

为什么用 dataclass 而不是直接用字典：
  - 字段名写错（比如把 walkers 写成 walker）时立刻报错，而不是悄悄用了默认值；
  - 每个字段的类型、单位、默认值都写在一处，本身就是文档；
  - 可以集中做合法性检查。

本模块是纯 Python，不依赖 CARLA，所以能脱离仿真器做单元测试。
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import yaml


class ConfigError(ValueError):
    """配置文件有问题（未知字段、取值不合法）。"""


@dataclass
class Mount:
    """传感器相对自车的安装位姿，CARLA 坐标约定：x 朝前、y 朝右、z 朝上（米）；角度单位是度。"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


@dataclass
class CameraConfig:
    width: int = 1280                 # 像素。默认 720p：之后送进视频生成模型时最常用的分辨率
    height: int = 720
    fov_deg: float = 90.0             # 水平视场角
    mount: Mount = field(default_factory=lambda: Mount(x=1.5, z=2.2))   # 车顶前部


@dataclass
class LidarConfig:
    enabled: bool = True
    channels: int = 64                # 线数
    points_per_second: int = 1_200_000
    range_m: float = 80.0
    upper_fov_deg: float = 10.0
    lower_fov_deg: float = -30.0
    mount: Mount = field(default_factory=lambda: Mount(z=2.0))


@dataclass
class TrafficConfig:
    vehicles: int = 40                # 背景车辆数（不含自车）
    walkers: int = 40                 # 行人数


@dataclass
class EgoConfig:
    blueprint: str = "vehicle.tesla.model3"
    spawn_index: Optional[int] = None  # 指定用地图的第几个出生点；None 表示由种子随机决定


@dataclass
class WeatherConfig:
    """天气 = 一个预设 + 若干覆盖项。

    preset 是 CARLA 自带预设的名字（ClearNoon、HardRainNoon、ClearSunset、ClearNight ……）。
    overrides 用来在预设基础上改个别参数，例如 {fog_density: 40}。
    可用的参数名见 capture/weather.py 的 WEATHER_FIELDS。
    """
    preset: str = "ClearNoon"
    overrides: Dict[str, float] = field(default_factory=dict)


@dataclass
class ScenarioConfig:
    """可选的 OpenSCENARIO 场景。xosc 为空字符串时不用场景，走原来的随机交通。

    有场景时的规则（实现在 recorder.py / scenario.py）：
      - 交通完全由 .xosc 决定：自车和其他实体都由场景生成，traffic.* 和 ego.* 不起作用。
      - 地图以 .xosc 的 LogicFile 为准；与配置的 map 不一致时报错（不会悄悄换图）。
      - 不做预热：场景建好即开始，第 0 帧对应场景时间一个步长。warmup_s 不起作用。
      - duration_s 是上限：场景提前结束就提前停，再多录 extra_frames_after_end 帧。
      - 天气仍由 weather 决定，.xosc 里的天气设置被忽略。

    xosc 的相对路径相对于"当前工作目录"解析（与命令行的 --out 一致），不是相对于配置文件所在目录。
    """
    xosc: str = ""                      # .xosc 文件路径；空字符串 = 不用场景
    extra_frames_after_end: int = 0     # 场景结束后再录多少帧（帧，不是秒）
    background_traffic: bool = False    # 是否叠加 Traffic Manager 的随机背景交通（第一版尚未支持）

    @property
    def enabled(self) -> bool:
        return bool(self.xosc)


@dataclass
class CaptureConfig:
    name: str = "capture"             # 这段数据的名字，只用于标识
    seed: int = 0                     # 决定交通的全部随机性：出生点、车型、行人、Traffic Manager
    map: str = "Town10HD_Opt"
    fps: int = 20                     # 仿真与传感器的帧率；固定步长 = 1 / fps 秒
    duration_s: float = 10.0          # 采集时长（仿真时间）
    warmup_s: float = 2.0             # 采集前先空跑的时间：让车辆落地、起步，这段不保存
    max_label_distance_m: float = 80.0   # 只为离自车这个距离以内的目标生成真值
    hide_static_vehicles: bool = True    # 隐藏地图自带的"布景"停放车辆（它们不是 actor，会造成漏标）
    save_preview: bool = True            # 额外保存一段画了真值框的预览视频
    ego: EgoConfig = field(default_factory=EgoConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    lidar: LidarConfig = field(default_factory=LidarConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    scenario: ScenarioConfig = field(default_factory=ScenarioConfig)

    # ---- 由上面的字段推出来的量 ------------------------------------------
    @property
    def fixed_delta_s(self) -> float:
        """仿真固定步长（秒）。"""
        return 1.0 / self.fps

    @property
    def num_frames(self) -> int:
        """要保存的帧数。场景模式下是上限：场景提前结束时实际保存的帧数会少于它。"""
        return int(round(self.duration_s * self.fps))

    @property
    def warmup_frames(self) -> int:
        return int(round(self.warmup_s * self.fps))

    def to_dict(self) -> Dict[str, Any]:
        """转成普通字典，用于写进 meta.json。"""
        return dataclasses.asdict(self)

    def validate(self) -> None:
        """检查取值是否合理。发现问题就报错，而不是带着错误的配置跑完一整段采集。"""
        problems = []
        if self.fps <= 0:
            problems.append("fps 必须为正")
        if self.duration_s <= 0:
            problems.append("duration_s 必须为正")
        if self.warmup_s < 0:
            problems.append("warmup_s 不能为负")
        if self.traffic.vehicles < 0 or self.traffic.walkers < 0:
            problems.append("traffic.vehicles 和 traffic.walkers 不能为负")
        if self.camera.width <= 0 or self.camera.height <= 0:
            problems.append("camera.width 和 camera.height 必须为正")
        if not 1.0 <= self.camera.fov_deg < 180.0:
            problems.append("camera.fov_deg 必须在 [1, 180) 之间")
        if self.lidar.enabled and self.lidar.range_m <= 0:
            problems.append("lidar.range_m 必须为正")
        if self.max_label_distance_m <= 0:
            problems.append("max_label_distance_m 必须为正")
        if self.scenario.extra_frames_after_end < 0:
            problems.append("scenario.extra_frames_after_end 不能为负")
        if self.scenario.background_traffic:
            # 叠加背景交通要回答几个还没定的问题：背景车的 track_id 接在场景实体后面怎么编、
            # Traffic Manager 的车会不会挡住场景里的触发条件 …… 所以先明确报错，而不是半支持。
            problems.append("scenario.background_traffic=true 尚未支持（第一版场景模式只有 .xosc 里声明的实体）")
        if problems:
            raise ConfigError("配置不合法：" + "；".join(problems))


# --------------------------------------------------------------------------
# 字典 → dataclass
# --------------------------------------------------------------------------
def _from_dict(cls, data: Any, path: str = "", base: Any = None):
    """把（可能嵌套的）字典填进 dataclass；遇到 dataclass 里没有的键就报错。

    递归处理嵌套：如果某个字段本身的类型也是 dataclass（例如 camera、camera.mount），
    就对那一层字典再调用一次自己。path 记录当前所在的位置，只用来把报错信息写清楚。

    base 是"这一层的默认值"。合并规则是：以 base 为起点，只覆盖字典里写出的字段。
    这一点对 mount 很重要：相机默认装在 x = 1.5 m 处，如果配置里只写了 mount: {z: 1.8}，
    x 应该保持 1.5，而不是变回 Mount 类自己的默认值 0。
    """
    base = cls() if base is None else base
    if data is None:
        return base
    if not isinstance(data, dict):
        raise ConfigError(f"{path or '配置'} 应该是一个映射（键: 值），实际是 {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ConfigError(f"{path or '配置'} 里有未知字段 {sorted(unknown)}；可用字段：{sorted(fields)}")
    kwargs = {name: getattr(base, name) for name in fields}      # 起点：这一层的默认值
    for key, value in data.items():
        default = kwargs[key]
        if dataclasses.is_dataclass(default):
            kwargs[key] = _from_dict(type(default), value, f"{path}{key}.", base=default)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def config_from_dict(data: Optional[Dict[str, Any]]) -> CaptureConfig:
    cfg = _from_dict(CaptureConfig, data or {})
    cfg.validate()
    return cfg


def load_config(path: str) -> CaptureConfig:
    """读取 YAML 配置文件。文件里没写的字段使用默认值。"""
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f))
