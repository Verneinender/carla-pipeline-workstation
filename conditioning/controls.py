"""控制信号（control signals）：把仿真器的精确真值变成条件视频生成模型能吃的"控制图"。纯计算，不 import carla。

一、什么是条件生成的控制信号
--------------------------------
Cosmos Transfer、ControlNet 这类模型做的是"条件生成"：除了文字提示词，还给模型一组与目标视频
逐像素对齐的图（控制信号），模型生成的视频要在这些图规定的方面与之相符，其余方面由提示词自由发挥。
我们的用法：同一段仿真，控制信号来自真值，提示词换成"雨天""黄昏"等，模型生成外观不同、但
结构相同的视频——于是原来的标签（3D 框、2D 框、分割）有希望在生成视频上继续成立。
"有希望"而不是"一定"：控制只是软约束（control_weight），所以之后要量化"生成之后标签还成不成立"。

二、每种信号约束什么、不约束什么
--------------------------------
| 控制      | 约束                                   | 不约束                         |
|-----------|----------------------------------------|--------------------------------|
| depth     | 场景的几何：物体在哪、多远、表面朝向的大致起伏 | 颜色、纹理、光照、物体类别        |
| semantic  | 每个像素属于哪一类（路、车、人……）与区域轮廓 | 同一类内部的纹理和外观；同类的两个相邻物体之间的分界 |
| instance  | 每个交通参与者的区域，相邻同类物体也分得开 | 类别（颜色只表示"哪一个"，不表示"是什么"） |
| edge      | 细的结构线：车道线、杆、标志牌、路沿的位置 | 区域内部的颜色；被掩蔽类别的任何细节 |
| vis(blur) | 低频的颜色和明暗布局（模糊后的原 RGB）   | 高频细节；它会把原图的天气光照一起带过去，所以换天气时通常不用或权重很低 |

三、为什么深度用对数并反相（与 CARLA 官方脚本 carla_cosmos_gen.py 的 depth_to_log_grayscale 一致）
--------------------------------
- 对数：8 位灰度只有 256 级。线性刻度下 0–1000 米每级约 3.9 米，近处 20 米内的全部细节挤在 5 级里；
  对数刻度下每级是固定的"相对"变化（[0.01, 1000] 米时每级约 4.6%），近处和远处同样有分辨率。
  这与人眼和单目深度网络的特性一致：远处的绝对误差本来就大，相对误差才有意义。
- 反相（近亮远暗）：单目深度网络（Depth Anything 等，Cosmos 现算深度用的就是 VideoDepthAnything）输出的是
  视差（≈ 1/深度），近处值大、显示为亮。训练时模型见到的深度控制是这种风格，我们保持同一方向。
  天空（CARLA 里是 1000 米）因此是纯黑。

四、为什么边缘要按语义掩蔽（官方 masked_edges_from_semseg 的做法）
--------------------------------
直接对 RGB 做 Canny，得到的边缘大量来自纹理和光照：树叶、楼面窗格、阴影边界、雨滴。
这些边缘会把"晴天的阴影""原来的楼面纹理"也钉死在生成结果里，换天气就失去意义。
官方做法：只保留路面、人行道、车道线、杆、交通灯、标志等"结构性"类别的像素（其余置黑），再做 Canny。
这样边缘控制只约束几何结构线，外观留给提示词。注意被保留区域与黑色区域的交界也会产生边缘（区域轮廓）。

坐标与通道约定：本模块所有彩色图都是 OpenCV 的 BGR 顺序（与项目其他代码一致），调色板常量写成 RGB
（与文档和 CARLA 源码一致），在函数内部翻转。所有图都是 H×W（像素坐标 u 向右、v 向下）。
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 深度
# ---------------------------------------------------------------------------

# 官方 depth_to_log_grayscale 的默认裁剪范围（米）。CARLA 深度的量程上限是 1000 米（天空）。
DEPTH_NEAR_M = 0.01
DEPTH_FAR_M = 1000.0


def depth_control(depth_m: np.ndarray, near_m: float = DEPTH_NEAR_M, far_m: float = DEPTH_FAR_M) -> np.ndarray:
    """深度（米，H×W）→ 对数、反相的 8 位灰度（H×W，uint8）。公式与官方脚本逐项一致：

        d = clip(depth_m, near_m, far_m)
        n = (ln d − ln near) / (ln far − ln near)      0 = 最近，1 = 最远
        gray = floor((1 − n) · 255)                      近处亮、远处暗

    手算：near → 255，far → 0，几何中点 √(near·far) → n = 0.5 → 127.5 → 127（截断，不是四舍五入）。
    官方用 astype(uint8) 截断，我们也截断，这样同一深度两边输出完全相同。
    """
    clipped = np.clip(depth_m.astype(np.float64), near_m, far_m)
    norm = (np.log(clipped) - np.log(near_m)) / (np.log(far_m) - np.log(near_m))
    return ((1.0 - norm) * 255.0).astype(np.uint8)


def depth_from_control(gray: np.ndarray, near_m: float = DEPTH_NEAR_M, far_m: float = DEPTH_FAR_M) -> np.ndarray:
    """depth_control 的反函数：8 位灰度 → 深度（米，float32）。用于量化视频压缩对深度的影响。

    因为编码时是截断，灰度 g 对应的是区间 (1−n)·255 ∈ [g, g+1)，取区间中点 g + 0.5 反算，
    这样量化误差对称，最大相对误差约为每级相对步长的一半：
        每级步长 = (far/near)^(1/255) − 1 ≈ 4.6%（默认范围），所以无压缩时最大误差约 ±2.3%。
    g = 255 的区间中点超出 [0, 1]，裁剪回去，对应 near。
    """
    inv = np.clip((gray.astype(np.float64) + 0.5) / 255.0, 0.0, 1.0)
    norm = 1.0 - inv
    return np.exp(np.log(near_m) + norm * (np.log(far_m) - np.log(near_m))).astype(np.float32)


# ---------------------------------------------------------------------------
# 语义分割：CityScapes 调色板
# ---------------------------------------------------------------------------

# CARLA 0.9.16 的 CityScapes 调色板（RGB），下标就是语义标签（与 capture/classes.py 的 TAG_NAMES 一一对应，0–28）。
# 出处：CARLA 源码 LibCarla/source/carla/image/CityScapesPalette.h；客户端的
# carla.ColorConverter.CityScapesPalette 就用这张表（转换在客户端的 libcarla 里做）。
# 实测核对：在本机 carla 0.9.16 客户端的 libcarla.cpython-310-x86_64-linux-gnu.so 里按字节搜索
# "0,0,0,128,64,128,244,35,232,70,70,70"，找到连续 87 字节，与下表逐项相同。
# 注意：CARLA 自带的 PythonAPI/examples/open3d_lidar.py 里 Terrain 写成 (145, 170, 100)，与库里的
# (152, 251, 152) 不同——那个示例只用于给点云上色，以库为准。
CITYSCAPES_PALETTE_RGB = np.array([
    (0, 0, 0),         # 0  Unlabeled
    (128, 64, 128),    # 1  Roads
    (244, 35, 232),    # 2  Sidewalks
    (70, 70, 70),      # 3  Buildings
    (102, 102, 156),   # 4  Walls
    (190, 153, 153),   # 5  Fences
    (153, 153, 153),   # 6  Poles
    (250, 170, 30),    # 7  TrafficLight
    (220, 220, 0),     # 8  TrafficSigns
    (107, 142, 35),    # 9  Vegetation
    (152, 251, 152),   # 10 Terrain
    (70, 130, 180),    # 11 Sky
    (220, 20, 60),     # 12 Pedestrians
    (255, 0, 0),       # 13 Rider
    (0, 0, 142),       # 14 Car
    (0, 0, 70),        # 15 Truck
    (0, 60, 100),      # 16 Bus
    (0, 80, 100),      # 17 Train（与 Bus 只差 20，是调色板里最近的一对，压缩后最容易混）
    (0, 0, 230),       # 18 Motorcycle
    (119, 11, 32),     # 19 Bicycle
    (110, 190, 160),   # 20 Static
    (170, 120, 50),    # 21 Dynamic
    (55, 90, 80),      # 22 Other
    (45, 60, 150),     # 23 Water
    (157, 234, 50),    # 24 RoadLines
    (81, 0, 81),       # 25 Ground
    (150, 100, 100),   # 26 Bridge
    (230, 150, 140),   # 27 RailTrack
    (180, 165, 180),   # 28 GuardRail
], dtype=np.uint8)
NUM_TAGS = len(CITYSCAPES_PALETTE_RGB)

# 256 项查找表（BGR）：标签是 uint8，超出 0–28 的未知标签一律画成黑色（= Unlabeled），反查时也回到 0
_PALETTE_LUT_BGR = np.zeros((256, 3), dtype=np.uint8)
_PALETTE_LUT_BGR[:NUM_TAGS] = CITYSCAPES_PALETTE_RGB[:, ::-1]


def semantic_control(tags: np.ndarray) -> np.ndarray:
    """语义标签图（H×W，uint8）→ CityScapes 彩色图（H×W×3，BGR）。"""
    return _PALETTE_LUT_BGR[tags.astype(np.uint8)]


def nearest_color_index(bgr: np.ndarray, colors_bgr: np.ndarray) -> np.ndarray:
    """对每个像素找欧氏距离最近的候选颜色，返回候选的下标（H×W，int64）。

    为什么不直接逐像素算：1280×720 × 29 种颜色的距离矩阵有 2700 万项。解码后的视频虽然有压缩噪声，
    但不同颜色的种类通常只有几万种，所以先对颜色去重（把 BGR 打包成一个 24 位整数），只对去重后的颜色
    算距离，再用 np.unique 的 inverse 映射回每个像素。结果与逐像素计算完全相同。
    """
    h, w = bgr.shape[:2]
    packed = (bgr[..., 0].astype(np.int64) << 16) | (bgr[..., 1].astype(np.int64) << 8) | bgr[..., 2]
    uniq, inverse = np.unique(packed.reshape(-1), return_inverse=True)
    uniq_bgr = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.float32)
    cand = colors_bgr.reshape(-1, 3).astype(np.float32)
    dist = ((uniq_bgr[:, None, :] - cand[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(dist, axis=1)[inverse].reshape(h, w)


def semantic_from_control(bgr: np.ndarray) -> np.ndarray:
    """彩色语义图（可能经过有损压缩）→ 语义标签（H×W，uint8），按"最近的调色板颜色"反查。"""
    return nearest_color_index(bgr, CITYSCAPES_PALETTE_RGB[:, ::-1]).astype(np.uint8)


# ---------------------------------------------------------------------------
# 实例分割：按 track_id 着色
# ---------------------------------------------------------------------------

# 黄金分割角：色相每次前进 0.618 圈（≈ 222.5°，等价于反方向 137.5°）。
# 这是"在圆上撒点"最均匀的序列：任意前 N 个点都把圆分得差不多均匀，且相邻编号的色相至少差 137.5°。
_GOLDEN = 0.6180339887498949


def track_colors_bgr(track_ids: Iterable[int]) -> np.ndarray:
    """track_id → 颜色（N×3，uint8，BGR）。纯函数：同一 track_id 永远同一颜色，跨运行、跨天气稳定。

    色相 = frac(track_id · 0.618…)，饱和度 1，亮度在 1.0 和 0.7 之间交替（按 ⌊track_id·0.618⌋ 的奇偶），
    让色相接近的两个编号在亮度上再拉开一点。亮度至少 0.7（≥ 178），离黑色背景很远。
    """
    ids = np.asarray(list(track_ids) if not isinstance(track_ids, np.ndarray) else track_ids, dtype=np.int64)
    pos = ids * _GOLDEN
    hue = pos - np.floor(pos)                                # [0, 1)
    value = np.where(np.floor(pos).astype(np.int64) % 2 == 0, 1.0, 0.7)
    # HSV → RGB（饱和度 = 1）。手写而不用 cv2.cvtColor，避免 OpenCV 8 位 HSV 把色相量化到 180 级
    h6 = hue * 6.0
    sector = np.floor(h6).astype(np.int64) % 6
    f = h6 - np.floor(h6)
    p = np.zeros_like(f)
    q = 1.0 - f
    t = f
    one = np.ones_like(f)
    r = np.choose(sector, [one, q, p, p, t, one])
    g = np.choose(sector, [t, one, one, q, p, p])
    b = np.choose(sector, [p, p, t, one, one, q])
    rgb = np.stack([r, g, b], axis=-1) * value[..., None]
    return np.round(rgb[..., ::-1] * 255.0).astype(np.uint8)


def instance_control(track_id: np.ndarray) -> np.ndarray:
    """track_id 图（H×W，int；-1 = 不属于任何交通参与者）→ 彩色实例图（H×W×3，BGR）。

    背景（-1）一律黑色，不按语义着色。理由：
    1. 实例视频只回答"哪一个"，语义视频已经回答了"是什么"；背景若用调色板颜色，某个 track 的颜色可能
       恰好接近某个调色板颜色，压缩后"颜色 → track"的反查就会混淆。黑底时 track 颜色（亮度 ≥ 0.7）与背景相距很远。
    2. Cosmos Transfer2.5 现算 seg 控制时（GroundingDINO + SAM2，见其 datasets/augmentors/seg.py），
       没被分割到的像素也是黑色（输出初始化为 0），黑底更接近模型训练时见过的样子。
    """
    out = np.zeros(track_id.shape + (3,), dtype=np.uint8)
    present = np.unique(track_id)
    present = present[present >= 0]
    if present.size:
        colors = track_colors_bgr(present)
        # 先把 track_id 映射成 present 里的下标，再一次性取颜色
        idx = np.searchsorted(present, np.clip(track_id, 0, None))
        mask = track_id >= 0
        out[mask] = colors[idx[mask]]
    return out


def instance_from_control(bgr: np.ndarray, candidate_tracks: Sequence[int]) -> np.ndarray:
    """彩色实例图 → track_id（H×W，int32；黑色 → -1）。

    只在"候选 track"里找最近颜色：解码生成视频时，候选来自同一帧 labels/NNNNNN.json 里的目标列表，
    这是实际使用时就有的信息。把候选限制在一帧之内，比在全部上百个 track 里找可靠得多。
    """
    cands = np.asarray(sorted(set(int(t) for t in candidate_tracks)), dtype=np.int64)
    colors = np.concatenate([np.zeros((1, 3), np.uint8), track_colors_bgr(cands)], axis=0)
    idx = nearest_color_index(bgr, colors)
    lookup = np.concatenate([[-1], cands]).astype(np.int32)
    return lookup[idx]


# ---------------------------------------------------------------------------
# 边缘：按语义掩蔽后 Canny
# ---------------------------------------------------------------------------

# 官方 filter_semantic_classes.yaml 的 canny_classes 实际生效的类别（用标签编号表达）。
# 官方脚本里语义图是 BGR 顺序，yaml 里的颜色按 cv2.inRange 原样比较，所以只有"按 BGR 写"的那一份颜色真正生效：
#   [128,64,128] Roads(1)、[232,35,244] Sidewalks(2)、[81,0,81] Ground(25)、[50,234,157] RoadLines(24)、
#   [80,90,55] Other(22)、[0,220,220] TrafficSigns(8)、[30,170,250] TrafficLight(7)、[153,153,153] Poles(6)。
# 注释为 "vehicles" 的 [140,0,0] 按 BGR 是 RGB (0,0,140)，调色板里没有这个颜色（Car 是 (0,0,142)），所以不生效。
# 官方示例 artifacts/edges.mp4 目测也是如此：车只有外轮廓（与路面交界），车身内部没有边缘。
OFFICIAL_CANNY_TAGS: Tuple[int, ...] = (1, 2, 6, 7, 8, 22, 24, 25)
# yaml 注释所表达的意图（多了车辆 Car=14），供需要时选用
OFFICIAL_CANNY_TAGS_WITH_CAR: Tuple[int, ...] = OFFICIAL_CANNY_TAGS + (14,)

EDGE_GAUSSIAN_KSIZE = (5, 5)
EDGE_GAUSSIAN_SIGMA = 1.0
EDGE_CANNY_LOW = 100
EDGE_CANNY_HIGH = 200


def edge_control(
    bgr: np.ndarray,
    tags: np.ndarray,
    keep_tags: Sequence[int] = OFFICIAL_CANNY_TAGS,
    gaussian_ksize: Tuple[int, int] = EDGE_GAUSSIAN_KSIZE,
    gaussian_sigma: float = EDGE_GAUSSIAN_SIGMA,
    canny_low: int = EDGE_CANNY_LOW,
    canny_high: int = EDGE_CANNY_HIGH,
) -> np.ndarray:
    """RGB（BGR 顺序）+ 语义标签 → 边缘图（H×W，uint8，边缘 255、其余 0）。步骤与官方 masked_edges_from_semseg 相同：

    1. 整张 RGB 先高斯模糊（5×5，σ=1）去掉像素级噪声——先模糊再掩蔽，掩蔽边界处用的是模糊后的值；
    2. 只保留 keep_tags 类别的像素，其余置黑；
    3. 转灰度后 Canny(100, 200)。

    一处有意的不同：官方把 BGR 图当成 RGB 转灰度（cv2.COLOR_RGB2GRAY，R、B 的权重对调），
    这里用正确的 COLOR_BGR2GRAY。两者只在红/蓝色差大的地方让个别边缘出现或消失。
    """
    blurred = cv2.GaussianBlur(bgr, tuple(gaussian_ksize), gaussian_sigma)
    mask = np.isin(tags, np.asarray(keep_tags, dtype=tags.dtype))
    masked = np.zeros_like(bgr)
    masked[mask] = blurred[mask]
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, canny_low, canny_high)


# ---------------------------------------------------------------------------
# 模糊（Transfer 的 vis 控制）
# ---------------------------------------------------------------------------

BLUR_SIGMA_PX = 5.0


def blur_control(bgr: np.ndarray, sigma_px: float = BLUR_SIGMA_PX) -> np.ndarray:
    """RGB → 高斯模糊后的 RGB。

    Transfer 的 vis 控制本来由模型现算（双边滤波 + 降采样再升采样，强度用 very_low…very_high 预设），
    这里只是一个近似，不复现它的预设，仅在显式要求时导出。sigma 单位是像素。
    """
    return cv2.GaussianBlur(bgr, (0, 0), sigma_px)


# ---------------------------------------------------------------------------
# 缩放：在"源数据"上缩放，再计算控制
# ---------------------------------------------------------------------------

def resize_sources(
    bgr: np.ndarray, depth_m: np.ndarray, tags: np.ndarray, track_id: np.ndarray, size_wh: Optional[Tuple[int, int]]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把一帧的源数据缩放到 size_wh = (宽, 高)；None 表示不缩放。

    为什么缩放源数据而不是缩放控制图：控制图是由源数据算出来的，先缩放源数据再计算，每种控制都"天生"是目标分辨率。
    - RGB：INTER_AREA（缩小时按面积平均，不产生摩尔纹）；
    - 语义标签、track_id：必须最近邻（INTER_NEAREST）。标签是类别编号不是数值，插值会在两个类别交界处
      造出"中间编号"——例如 Car(14) 和 Bus(16) 之间插出 Truck(15)，或在着色后造出调色板之外的颜色；
    - 深度：也用最近邻。线性插值会在前景物体和远处背景交界处造出"悬在半空"的中间深度。
    边缘在缩放后的 RGB 和标签上重新做 Canny，所以边缘线仍是 1 像素宽、纯黑白。
    """
    if size_wh is None or tuple(size_wh) == (bgr.shape[1], bgr.shape[0]):
        return bgr, depth_m, tags, track_id
    w, h = int(size_wh[0]), int(size_wh[1])
    shrinking = w * h < bgr.shape[0] * bgr.shape[1]
    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR)
    depth_m = cv2.resize(depth_m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    tags = cv2.resize(tags.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    track_id = cv2.resize(track_id.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
    return bgr, depth_m, tags, track_id


def scale_intrinsics(k: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> np.ndarray:
    """缩放图像后的内参（3×3）。

    本项目的像素约定（docs/DATA_FORMAT.md）：像素 (u, v) 占据 [u, u+1) × [v, v+1)，坐标是连续的"像素角点"坐标，
    CARLA 的 cx = W/2 正是图像中心。这种约定下缩放就是坐标整体乘 s：fx' = s·fx，cx' = s·cx
    （x、y 方向分别用各自的倍数）。若用"整数坐标在像素中心"的约定，才需要 ±0.5 的修正。"""
    sx = dst_wh[0] / src_wh[0]
    sy = dst_wh[1] / src_wh[1]
    out = np.array(k, dtype=np.float64).copy()
    out[0, :] *= sx
    out[1, :] *= sy
    return out
