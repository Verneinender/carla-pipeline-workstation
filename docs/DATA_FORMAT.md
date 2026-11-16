# 数据格式

本文说明 `scripts/03_capture.py` 生成的数据长什么样、每个数值是什么含义、用的是哪个坐标系。
读写代码在 `capture/dataset.py`，格式版本号是 `2`（与版本 1 的差别见文末"版本历史"）。

数据有两种交通来源，格式相同：

- **随机交通**：Traffic Manager 控制的车辆和 AI 行人，由配置的 `seed` 决定。
- **场景**：OpenSCENARIO（`.xosc`）脚本化场景，由 ScenarioRunner 的行为树控制（配置的 `scenario.xosc` 非空时）。

## 目录结构

一次采集生成一个目录（一个 sequence）：

```
<sequence>/
├── meta.json             整段不变的信息
├── rgb/000000.png        彩色图
├── depth/000000.png      深度（CARLA 原始编码）
├── instance/000000.png   实例分割（CARLA 原始编码）
├── lidar/000000.npz      语义 LiDAR 点云（配置里关掉 LiDAR 时没有这个目录）
├── labels/000000.json    这一帧的位姿和真值
└── preview.mp4           画了真值框的预览视频（可选）
```

文件名是 6 位帧号，从 0 开始。同一个帧号的所有文件来自同一个仿真时刻。

三台相机（RGB、深度、实例分割）的安装位姿、分辨率、视场角完全相同，所以像素一一对应：
RGB 图上 `(u, v)` 处的物体，深度是深度图的 `(u, v)`，编号是实例图的 `(u, v)`。

## 坐标系

数据里出现两种坐标约定，每个字段用哪一种都在下文标明。

| 名称 | 轴向 | 用在哪里 |
|---|---|---|
| CARLA 坐标（左手系） | x 前、y 右、z 上 | 所有 4×4 位姿矩阵：`ego_world`、`camera_world`、`lidar_world`、`sensor_to_ego` |
| 右手车体坐标 | x 前、y 左、z 上 | 3D 框 `box3d`、LiDAR 点云 `xyz` |

两者只差 y 轴的方向：把 y 取反，绕 z 轴的转角 yaw 也取反，就从一个换到另一个。
右手坐标与 ROS、KITTI、nuScenes 的约定一致，方便直接对接现成的检测代码。

位姿矩阵的含义统一是"把子坐标系里的点变到父坐标系"。例如 `camera_world` 把相机坐标系里的点变到世界坐标系。

像素坐标：`u` 向右、`v` 向下，原点在图像左上角。像素 `(u, v)` 占据的区域是 `[u, u+1) × [v, v+1)`。

## meta.json

| 字段 | 含义 |
|---|---|
| `format_version` | 格式版本，目前是 2 |
| `name`、`created`、`code_commit` | 配置里的名字、生成时间（UTC）、生成这段数据的代码提交号 |
| `config` | 完整的采集配置。用它重新运行可以得到相同的交通 |
| `carla` | 客户端和服务器的版本 |
| `map` | 地图名 |
| `weather` | 实际生效的每一个天气参数（不只是预设名） |
| `fixed_delta_s` | 仿真步长（秒），等于 1 / fps |
| `camera.intrinsics` | 3×3 内参矩阵 K |
| `camera.sensor_to_ego` | 相机 → 自车的 4×4 矩阵（CARLA 坐标） |
| `lidar.sensor_to_ego` | LiDAR → 自车的 4×4 矩阵（CARLA 坐标） |
| `categories` | 类别表，`category_id` 是这个列表的下标 |
| `actors` | 每个交通参与者的 `track_id`、本次运行的 `actor_id`、蓝图名 `type_id`、场景实体名 `role`（随机交通为 `null`） |
| `spawned` | 实际生成的车辆数、行人数，被隐藏的静态车辆数 |
| `frames` | 实际保存的帧数。场景提前结束时少于 `duration_s × fps` |
| `scenario` | 场景信息，见下表；随机交通为 `null` |
| `stats` | 各类别的可见标注数；未标注像素的统计；`image_quality`：RGB 渲染损坏检测（见下） |

### scenario（场景模式）

| 字段 | 含义 |
|---|---|
| `xosc` | `.xosc` 的文件名（不含目录） |
| `xosc_sha256` | `.xosc` 文件内容的 SHA-256。文件名可能被复用，哈希才能确定用的是哪一份 |
| `name`、`params` | 来自与 `.xosc` 同名的 `.json` 旁注文件（场景生成器写的）；没有旁注文件时为 `null` |
| `site` | 场景选址：`road_id`、`lane_id`、`start_s_m`、`map_name`，同样来自旁注文件；没有时为 `null` |
| `entities` | 每个场景实体的 `role`（`.xosc` 里 ScenarioObject 的 name）、`track_id`、`actor_id`、`type_id`，按 `track_id` 排序 |
| `end_frame` | 场景结束（行为树不再是 RUNNING）的第一帧的帧号；到 `duration_s` 上限仍未结束时为 `null` |
| `end_reason` | `scenario_finished`（场景自己结束）或 `duration_limit`（被时长上限截断） |

场景模式的几条规则：

- 不预热：场景建好即开始。第 0 帧对应场景时间一个步长（0.05 秒），即场景时间 = `time_s + fixed_delta_s`。
- 场景结束后再录 `config.scenario.extra_frames_after_end` 帧，然后停止。所以 `frames = end_frame + 1 + extra_frames_after_end`（不超过上限）。
- `end_frame` 是行为树根节点报告结束的帧，比触发条件首次成立晚一两帧（SR 的停止信号要在树里逐层传递）。实测：
  Act 的 StopTrigger"场景时间 > 6.0 秒" → `end_frame` 121（场景时间 6.10 秒）；
  Storyboard 的 StopTrigger"> 9.0 秒" → `end_frame` 182（9.15 秒）。
  另外，Story 里所有事件都执行完时场景也会结束，可能早于 StopTrigger（例如行人横穿场景在 3.35 秒结束）。
- 天气只由配置决定，`.xosc` 里的天气设置被忽略（路面摩擦照常生效）；`weather` 字段就是实际生效的天气。

### stats.image_quality（RGB 渲染损坏检测）

采集时对每帧 RGB 做的检查（`capture/quality.py`），用来发现服务器偶发的渲染故障。
实测：GPU 满载时，曾有一段采集从第 30 帧起 RGB 出现大片品红泛色和过曝，而状态、深度、实例分割完全正常；原样重采就消失了。

| 字段 | 含义 |
|---|---|
| `corrupted_frames` | 疑似损坏的帧号列表 |
| `corrupted_ranges` | 同上，压缩成闭区间 `[[首帧, 末帧], …]` |
| `max_corruption_share` | 全段最大的"品红方向"像素比例：`min(R, B) − G ≥ 40` 的像素占比 |
| `max_frame_jump` | 全段最大的相邻帧 RGB 平均绝对差（0–255） |
| `thresholds` | 判定用的阈值：品红比例 > 0.02，或相邻帧差 > 40 |

阈值的依据（31 段干净数据，含大雨、夜间、14 段场景）：品红比例干净数据最大 0.41%，损坏帧最小 17.9%；
相邻帧差干净数据最大 20.4，损坏开始那一帧 58.7（之后的损坏帧之间变化不大，只靠品红比例判定）。

- 这是可选统计：本字段加入之前采集的数据没有它，读取时不会出错（`meta["stats"].get("image_quality")` 为 `None`）。
  加入它没有改变任何已有字段，格式版本仍是 2。
- 发现疑似损坏时，采集只打印警告、不中止；数据照常保存，是否重采由使用者决定。
- 对已有数据可以用 `scripts/03_check_images.py <目录…>` 从 PNG 重新扫描。

### 两种目标编号

| | `actor_id`（labels 里叫 `id`） | `track_id` |
|---|---|---|
| 来源 | CARLA 服务器分配 | 随机交通：按生成顺序，自车 0，车辆从 1 开始，行人接在后面。场景：自车 0，其余实体按 `.xosc` 里 Entities 的声明顺序 1、2 …… |
| 同一种子的两次采集里 | **不同**（服务器里一直累加） | **相同** |
| 用途 | 解码本次运行的实例图 | 跨运行、跨天气对应同一个目标 |

## rgb/NNNNNN.png

8 位三通道 PNG。用 OpenCV 读出来是 B、G、R 顺序。

## depth/NNNNNN.png

8 位三通道 PNG，保存的是 CARLA 的原始编码：一个 24 位整数拆成三个字节。

```
归一化深度 = (R + G·256 + B·65536) / (256³ − 1)
深度（米） = 归一化深度 × 1000
```

- R 是最低位，B 是最高位。
- 得到的是**到相机平面的垂直距离**，即光学坐标系里的 z，不是到相机光心的直线距离。
- 天空的值是量程上限（实测 999.9997 米）。
- 用 `capture.decode.decode_depth` 解码。

为什么存原始编码：PNG 能无损保存这三个字节，一个比特都不丢；先解码成米再存，要么文件很大，要么丢精度。

## instance/NNNNNN.png

8 位三通道 PNG，CARLA 的原始编码。

```
语义标签   = R
物体编号   = G + B·256
```

- 语义标签的含义见 `capture/classes.py` 的 `TAG_NAMES`（12 行人、13 骑手、14 轿车、15 卡车、16 公交、18 摩托车、19 自行车）。
- 对车辆和行人，物体编号是 `actor_id` 的低 16 位。骑手的像素与其所骑的车共用一个编号。
- 背景物体也有编号，但它们不是 actor。
- 用 `capture.decode.decode_instance` 解码；用 `SequenceReader.track_id_image` 换成 `track_id`。

## lidar/NNNNNN.npz

语义 LiDAR 一次完整扫描（每个仿真步转一圈）。

| 数组 | 形状与类型 | 含义 |
|---|---|---|
| `xyz` | N×3，float32 | 点的位置（米），**右手坐标的 LiDAR 坐标系** |
| `cos` | N，float32 | 入射角的余弦 |
| `actor_id` | N，uint32 | 打到的 actor 的编号；打到不是 actor 的物体时为 0。注意交通灯等也是 actor，有自己的编号，所以要结合 `tag` 判断 |
| `tag` | N，uint8 | 语义标签 |

注意：语义 LiDAR 是理想传感器，没有强度，也没有噪声和丢点。

## labels/NNNNNN.json

| 字段 | 含义 |
|---|---|
| `frame` | 帧号 |
| `time_s` | 从第 0 帧算起的仿真时间（秒） |
| `sim_frame` | 服务器的全局帧号，两次运行不同，只用于调试 |
| `ego_world` | 自车 → 世界，4×4（CARLA 坐标） |
| `camera_world` | 相机 → 世界，4×4（CARLA 坐标） |
| `lidar_world` | LiDAR → 世界，4×4（CARLA 坐标） |
| `scenario_status` | 场景行为树在本帧之后的状态：`RUNNING`、`SUCCESS`、`FAILURE`；随机交通为 `null`。场景结束后的帧保持结束时的状态 |
| `labels` | 目标列表，按距离由近到远 |

`labels` 里每个目标：

| 字段 | 含义 |
|---|---|
| `id` | 本次运行的 actor id |
| `track_id` | 跨运行稳定的编号 |
| `role` | 场景实体名（例如 `lead`、`walker`）；随机交通为 `null` |
| `category`、`category_id` | 类别名与编号：car、truck、bus、motorcycle、bicycle、pedestrian |
| `type_id` | CARLA 蓝图名，例如 `vehicle.audi.tt` |
| `box3d.center` | 3D 框中心 `[x, y, z]`（米），**右手自车坐标** |
| `box3d.size` | `[长, 宽, 高]`（米），全尺寸 |
| `box3d.yaw` | 绕 z 轴的朝向（弧度），右手坐标，范围 [−π, π] |
| `distance` | 框中心到自车原点的水平距离（米） |
| `speed` | 速度大小（米/秒），由相邻两帧的位移算出 |
| `bbox_amodal` | 完整 2D 框 `[x1, y1, x2, y2]`：3D 框投影的外接矩形，可能超出图像；目标完全在相机后方时为 `null` |
| `bbox_clipped` | 完整框裁到图像范围内的部分；与图像没有交集时为 `null` |
| `truncation` | 完整框落在图像之外的比例，0 到 1 |
| `visible_px` | 实例图里属于这个目标的像素数 |
| `bbox_visible` | 紧贴可见像素的 2D 框；没有可见像素时为 `null` |
| `box_fill` | `visible_px` 除以裁剪后完整框的面积 |
| `lidar_points` | 打在这个目标上的 LiDAR 点数 |

几点说明：

- 列表包含离自车 `max_label_distance_m` 以内的**所有**目标，包括相机视野之外和被完全遮挡的。
  是否算"可见"由使用者按 `visible_px`、`truncation`、`lidar_points` 自行筛选。
- 2D 检测的参照框应该用 `bbox_visible`。`bbox_amodal` 对细长目标偏松：行人的可见框宽度约为完整框的 62%。
- 行人的 3D 框按每帧的骨骼位置计算，尺寸随姿态变化。车辆的 3D 框尺寸固定。
- 两轮车的框包含骑手。

### 场景模式下的 track_id

场景里的 actor 由 ScenarioRunner 用批量命令生成，返回的顺序没有保证，所以不能按"第几个生成"编号。
规则是：`.xosc` 里 Property `type=ego_vehicle` 的车（通常叫 `hero`）为 0，其余 ScenarioObject 按文件里的声明顺序为 1、2 ……；
CARLA actor 与实体通过 actor 的 `role_name` 属性（等于实体名）对应。同一个 `.xosc` 的任何两次采集里，同一个实体的 `track_id` 相同。

## 读取示例

```python
from capture.dataset import SequenceReader

reader = SequenceReader("data/seq/clear_a")
frame = reader.load_frame(60)

frame.rgb          # H×W×3，uint8，BGR
frame.depth_m      # H×W，float32，米
frame.semantic     # H×W，uint8
frame.actor_id     # H×W，int32
frame.lidar["xyz"] # N×3，float32
for obj in frame.labels:
    if obj["visible_px"]:
        print(obj["track_id"], obj["category"], obj["distance"], obj["bbox_visible"])
```

## 可复现性

在以下三个条件下，同一份配置的两次采集里，自车和所有目标在每一帧的位置完全相同：

1. 每次采集是一个独立的进程；
2. 采集开始时重新加载地图；
3. 所有随机源都由配置里的 `seed` 决定。

`scripts/03_capture.py` 自动满足这三条。天气不影响交通：同一个种子在不同天气下的轨迹和 3D 真值相同。

实测结果（Town10HD_Opt，200 帧，40 辆车，40 个行人，`scripts/03_compare_runs.py`）：

| | 同配置两次 | 晴天对大雨 | 晴天对夜雾 |
|---|---|---|---|
| 自车位置最大差 | 0 m | 0 m | 0 m |
| 目标中心最大差（3428 对） | 0 m | 0 m | 0 m |
| 同一目标可见像素数的最大差 | 0 | 0 | 0 |
| 实例分割完全相同的像素 | 100.00% | 100.00% | 100.00% |
| 语义分割完全相同的像素 | 99.72% | 99.18% | 99.98% |
| 深度相差超过 1 厘米的像素 | 1.12% | 3.10% | 0.05% |
| RGB 平均绝对差（0–255） | 0.46 | 35.5 | 111.7 |

场景模式同样满足可复现：同一个 `.xosc`、同一个 `seed` 的两次采集，状态层完全一致，天气不影响场景。

图像不是逐比特可复现的。深度的差异像素里 82%–88% 是植被：树随风摆动，而风的动画不受仿真时间控制。
风力越大差异越多（大雨预设的风力是 100）。RGB 在同配置下的微小差异来自抗锯齿和同样的植被摆动。

## 版本历史

| 版本 | 变化 |
|---|---|
| 1 | 初版（只有随机交通） |
| 2 | 新增场景模式：`meta.json` 加 `scenario`、`actors[*].role`；每帧加 `scenario_status`、`labels[*].role`；`frames` 改为实际保存的帧数 |

`SequenceReader` 能读版本 1 和 2。读版本 1 时，缺少的 `scenario`、`role`、`scenario_status` 一律补成 `null`（`None`），
下游代码只需面对一种形状；`reader.format_version` 保留文件里的原始版本号。
