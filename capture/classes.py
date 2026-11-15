"""统一的类别定义。采集、评估、可视化都从这里取，避免各处各写一套、互相对不上。

类别的选法：与 COCO 数据集里的交通参与者类别一一对应
（person、bicycle、car、motorcycle、bus、truck）。
这样之后可以直接拿在 COCO 上预训练的检测器来对比，不需要再做类别映射的取舍。
"""
from __future__ import annotations

from typing import Iterable, Optional

# 本项目的类别编号。顺序一旦用于保存数据就不要再改。
CATEGORIES = ("car", "truck", "bus", "motorcycle", "bicycle", "pedestrian")
CATEGORY_ID = {name: i for i, name in enumerate(CATEGORIES)}

# CARLA 0.9.14 及以后的语义标签（CityObjectLabel），已在 0.9.16 中实测核对
TAG_PEDESTRIAN = 12
TAG_RIDER = 13       # 骑在两轮车上的人；在图像里与车共用同一个 actor 编号
TAG_CAR = 14
TAG_TRUCK = 15
TAG_BUS = 16
TAG_TRAIN = 17
TAG_MOTORCYCLE = 18
TAG_BICYCLE = 19

# 全部语义标签的名字（取自 carla.CityObjectLabel，单元测试会与 CARLA 的枚举核对）。
# 写成普通字典是为了让不依赖 carla 包的代码（比较、统计）也能把编号翻译成名字。
TAG_NAMES = {
    0: "Unlabeled", 1: "Roads", 2: "Sidewalks", 3: "Buildings", 4: "Walls", 5: "Fences", 6: "Poles",
    7: "TrafficLight", 8: "TrafficSigns", 9: "Vegetation", 10: "Terrain", 11: "Sky", 12: "Pedestrians",
    13: "Rider", 14: "Car", 15: "Truck", 16: "Bus", 17: "Train", 18: "Motorcycle", 19: "Bicycle",
    20: "Static", 21: "Dynamic", 22: "Other", 23: "Water", 24: "RoadLines", 25: "Ground", 26: "Bridge",
    27: "RailTrack", 28: "GuardRail",
}

# 属于"交通参与者"的全部标签：统计可见像素和检查标注完整性时用
DYNAMIC_TAGS = (TAG_PEDESTRIAN, TAG_RIDER, TAG_CAR, TAG_TRUCK, TAG_BUS, TAG_TRAIN,
                TAG_MOTORCYCLE, TAG_BICYCLE)

_TAG_TO_CATEGORY = {
    TAG_PEDESTRIAN: "pedestrian",
    TAG_CAR: "car",
    TAG_TRUCK: "truck",
    TAG_BUS: "bus",
    TAG_MOTORCYCLE: "motorcycle",
    TAG_BICYCLE: "bicycle",
}

# 对应到 COCO 的类别名（步骤 7 评估时用）
COCO_NAME = {
    "car": "car", "truck": "truck", "bus": "bus",
    "motorcycle": "motorcycle", "bicycle": "bicycle", "pedestrian": "person",
}


def category_from_tags(semantic_tags: Iterable[int], type_id: str = "") -> Optional[str]:
    """由 actor 的语义标签决定类别；无法归类时返回 None。

    actor.semantic_tags 可能含多个标签（两轮车实测是 [18, 4] 这样的组合），
    这里取第一个属于交通参与者的标签。
    """
    for tag in semantic_tags:
        category = _TAG_TO_CATEGORY.get(int(tag))
        if category is not None:
            return category
    # 兜底：个别 actor 没有语义标签时，按蓝图名判断
    if type_id.startswith("walker."):
        return "pedestrian"
    if type_id.startswith("vehicle."):
        return "car"
    return None
