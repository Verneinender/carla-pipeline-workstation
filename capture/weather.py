"""天气：预设加覆盖项 → CARLA 的 WeatherParameters。

CARLA 的天气是一组连续的物理量，不是"晴 / 雨"这样的开关。主要参数：

    sun_altitude_angle      太阳高度角（度）。90 是正午头顶，0 是地平线，负值是夜晚
    sun_azimuth_angle       太阳方位角（度），决定影子朝哪边
    cloudiness              云量 0–100
    precipitation           降雨强度 0–100（只影响画面里的雨滴，不改变路面）
    precipitation_deposits  路面积水 0–100（水洼和反光）
    wetness                 路面湿润程度 0–100
    fog_density             雾的浓度 0–100
    fog_distance            雾开始出现的距离（米）
    wind_intensity          风力 0–100（树和雨的摆动）

实验结论（CARLA 0.9.16）：天气只改变画面，不改变交通。同一个种子在晴天和大雨下，
所有车辆和行人 300 帧内的位置完全相同。所以可以放心地"同一段交通换不同天气"。

本模块需要 carla 包（用到它的预设），但不需要连接服务器。
"""
from __future__ import annotations

from typing import Dict

import carla

# WeatherParameters 上可以设置的全部字段（CARLA 0.9.16）
WEATHER_FIELDS = (
    "cloudiness", "precipitation", "precipitation_deposits", "wind_intensity",
    "sun_azimuth_angle", "sun_altitude_angle", "fog_density", "fog_distance", "wetness",
    "fog_falloff", "scattering_intensity", "mie_scattering_scale", "rayleigh_scattering_scale",
    "dust_storm",
)


def available_presets():
    """CARLA 自带的天气预设名（WeatherParameters 上类型为 WeatherParameters 的类属性）。"""
    return sorted(name for name in dir(carla.WeatherParameters)
                  if isinstance(getattr(carla.WeatherParameters, name), carla.WeatherParameters))


def make_weather(preset: str, overrides: Dict[str, float]) -> "carla.WeatherParameters":
    """由预设名和覆盖项构造天气对象。预设名或参数名写错时报错，并列出可用的名字。"""
    base = getattr(carla.WeatherParameters, preset, None)
    if not isinstance(base, carla.WeatherParameters):
        raise ValueError(f"未知的天气预设 {preset!r}；可用：{available_presets()}")
    # 预设是全局共享的对象，直接改它会影响之后所有用到这个预设的地方，所以先复制一份
    weather = carla.WeatherParameters()
    for name in WEATHER_FIELDS:
        setattr(weather, name, getattr(base, name))
    for name, value in (overrides or {}).items():
        if name not in WEATHER_FIELDS:
            raise ValueError(f"未知的天气参数 {name!r}；可用：{list(WEATHER_FIELDS)}")
        setattr(weather, name, float(value))
    return weather


def weather_to_dict(weather: "carla.WeatherParameters") -> Dict[str, float]:
    """把天气对象转成普通字典，写进 meta.json，这样数据里记录的是实际生效的每一个数值。"""
    return {name: float(getattr(weather, name)) for name in WEATHER_FIELDS}
