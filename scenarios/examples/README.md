# 场景文件例子

这里是三个逻辑场景各用默认参数生成的具体场景，入库作为手边可读的例子：

| 文件 | 逻辑场景 | 一句话 |
|---|---|---|
| `lead_brake.xosc` | 前车急刹 | 同车道同速 8.33 m/s、沿车道相距 25 m；前车 2 s 时以 4 m/s² 刹停；两车直线距离 < 18 m 时自车以 5 m/s² 刹停 |
| `cut_in.xosc` | 相邻车道切入 | 右侧车道的车以 8.33 + 2.78 = 11.11 m/s 超过自车，领先 12 m（沿自车车道）时开始向左切入，随后减速到比自车慢 3.33 m/s（5 m/s）；自车反应 0.5 s 后也减到 5 m/s |
| `pedestrian_crossing.xosc` | 行人横穿 | 行人站在右侧路肩、自车前方 45 m（沿车道）处；自车接近到 25 m（直线距离）时行人以 1.5 m/s 横穿；自车在 15 m 时以 5 m/s² 刹停 |

每个 `.xosc` 旁边的同名 `.json` 是旁注：参数、选址、ISO 34502 类别，以及按参数预测的关键事件时刻。
重新生成：`conda run -n carla python scripts/04_generate_scenarios.py all --examples`。
生成器是 `scenarios/logical.py`；为什么文件要这样写（ScenarioRunner 的实测行为），见那个模块的说明。

下面逐段讲 `lead_brake.xosc`。文件里各段前面也有一行中文注释。

## 1. 文件头注释和 FileHeader

最前面的大段注释是生成器写的：逻辑场景名、选址、全部参数，以及由参数换算出来、实际写进文件的数值
（各实体的 s、切入场景换算后的触发阈值等）和几何来源（`xodr` = 用 .xodr 路网，`builtin_town10` = 用内置的
Town10 道路几何，两者生成的文件内容相同）。

**距离的定义**（详见 `scenarios/logical.py` 第五节）：
- 位置/间距类参数（`initial_gap_m`、`cutter_start_ahead_m`、`cut_in_gap_m`、`walker_ahead_m`）是**沿自车车道中心线的弧长**，
  就是自车真要开多少米。不在自车车道上的实体（相邻车道的切入车、路边的行人）取它在自车车道上的投影（同一个 s）。
- 触发距离类参数（`ego_brake_gap_m`、`trigger_distance_m`、`ego_brake_distance_m`）是两个中心的**直线距离**，SR 就是这么算的。
- `lane_change_distance_m` 是写进文件的名义值；SR 实际的变道过程与它不成稳定比例（实测 0.7–1.4 倍）。

```xml
<FileHeader description="lead_brake" author="carla-perception-pipeline" revMajor="1" revMinor="0" date="2026-01-01T00:00:00" />
```

`revMajor="1" revMinor="0"`：OpenSCENARIO 1.0。ScenarioRunner 0.9.16 只支持 1.0，所以只用 1.0 的写法和枚举名
（例如距离类型写 `cartesianDistance`，1.1 起改名 `euclidianDistance`）。日期写死，同样的参数总是生成同样的文件。

没有 `ParameterDeclarations`：参数在 Python 里已经代入，文件里全是具体数值。
这样每个文件自己就说清楚了一个具体场景，也绕开了 SR 对 `$参数` 支持不全的问题（控制器属性里的 `$参数` 不会被替换）。

## 2. RoadNetwork

```xml
<RoadNetwork><LogicFile filepath="Town10HD_Opt" /></RoadNetwork>
```

在 CARLA 里，`LogicFile` 写地图名即可，SR 据此确认当前地图。下面所有位置都用这张地图的 OpenDRIVE 道路坐标。

## 3. Entities：演员表

两个 `ScenarioObject`，名字就是角色名：

- `hero`：自车，蓝图 `vehicle.lincoln.mkz_2020`，`Property type=ego_vehicle`。必须放在第一个：下游按声明顺序分配稳定的 `track_id`（自车 0，其余 1、2……）。
- `lead`：前车，`vehicle.tesla.model3`，`type=simulation`。

`BoundingBox`、`Performance`、`Axles` 是 OpenSCENARIO 的必填项，SR 不用它们（真实尺寸来自 CARLA 蓝图）。

## 4. Init：开场

`Init` 里的动作在仿真开始时一次性执行。每个演员三件事：

1. **ControllerAction**：指定控制器 `simple_vehicle_control`，`max_deceleration` 是允许的最大减速度（自车 5.0、前车 4.0 m/s²）。
   为什么要指定：默认控制器是物理 PID，刹车末段减速度会突变到 15–27 m/s²；`simple_vehicle_control` 直接设定速度，减速度受 `max_deceleration` 限制。
   OpenSCENARIO 1.0 要求同时写一个 `OverrideControllerValueAction`，这里全部 `active="false"`，什么也不覆盖。
2. **TeleportAction + LanePosition**：放到道路 10、车道 -1 上，自车 `s=10`、前车 `s=33.9371`。
   为什么不是 35：`initial_gap_m = 25` 是沿车道的弧长，而 `s` 沿道路参考线量。道路 10 的前 62.5 m 是半径 39.4 m 的左转弧，
   -1 车道在弧的外侧（离参考线 1.75 m），比参考线长 1 + 1.75/39.4 = 1.044 倍，所以 25 m 车道只对应 25 / 1.044 = 23.94 m 的 s。
   不做这个换算，实测的间距会比设定大 4.4%（-2 车道上是 13%）。
   `offset` 永远是 0：SR 对 offset 的符号与标准相反，所以不用它做横向定位。
3. **SpeedAction**：初速度 8.33 m/s，`dynamicsShape="step"` 表示一步到位。

## 5. Story → Act → ManeuverGroup → Maneuver → Event → Action

```
Story LeadBrake_story
└── Act LeadBrake_act            StartTrigger：仿真时间 > 0；StopTrigger：仿真时间 > 10 s
    ├── ManeuverGroup LeadManeuverGroup（演员 lead）
    │   └── Maneuver LeadManeuver
    │       └── Event LeadBrakeEvent       StartTrigger：仿真时间 > 2 s
    │           └── Action LeadBrakeAction  SpeedAction → 0
    └── ManeuverGroup EgoManeuverGroup（演员 hero）
        └── Maneuver EgoManeuver
            └── Event EgoBrakeEvent        StartTrigger：hero 与 lead 的中心直线距离 < 18 m
                └── Action EgoBrakeAction   SpeedAction → 0
```

- **Act** 是"一幕"。它的 `StopTrigger`（仿真时间 > `duration_s`）结束整个场景。结束条件必须写在 Act 上：SR 不理会 Storyboard 级的 StopTrigger（文件末尾那个空的 `<StopTrigger />` 只是格式要求）。
- **Event** 由 `StartTrigger` 启动。两种触发都用到了：
  - `ByValueCondition / SimulationTimeCondition`：看全局量（仿真时间）。前车按时间刹车，可重复、与自车怎么开无关。
  - `ByEntityCondition / RelativeDistanceCondition`：看实体之间的关系。`TriggeringEntities` 是 hero，`entityRef` 是 lead，`cartesianDistance`、`freespace="false"` 表示两车中心的直线距离。
- **Action** 里的 `SpeedAction` 把目标速度改成 0。减速度由控制器的 `max_deceleration` 决定。
  `value="10.0" dynamicsDimension="time"` 不是"10 秒内减到 0"：SR 忽略 shape，把 value 当成这个动作保持运行的秒数。
  写成场景时长，动作就一直运行到 StopTrigger。否则两个事件都执行完时 Act 会提前结束，场景演不满 10 秒。

## 6. 读这些文件时要记住的 SR 行为

- `conditionEdge="rising"` 被 SR 忽略：条件只要为真就触发。一开始就为真的条件会在第一帧触发。
- Condition 的 `delay` 在 SR 里是"先等 delay 秒再开始检查条件"，不是"条件成立后再等"。所以这里不用 delay 表示反应时间。
  切入场景把反应时间换算成速度阈值：切入车速度降到 `cutter_speed − cutter_decel × ego_reaction_s` 以下时，自车开始减速。
- 变道（`cut_in.xosc`）只能用 `RelativeTargetLane` 加 `dynamicsDimension="distance"`。用 `"time"` 时 SR 会调用 `waypoint.next(inf)`，客户端进程段错误。
- 切入的触发条件是 `RelativeDistanceCondition`，类型 `longitudinal`，值是 `|Δs|`（两车所在路点的 s 差，取绝对值）。
  文件里写的阈值（例子里是 10.8433）不等于 `cut_in_gap_m = 12`：生成器先按匀速算出"沿自车车道领先 12 m"的时刻，
  再往前倒推切入车走约 4 m 的时间（SR 触发后要走这么远才开始横移），把那一刻的 |Δs| 写进文件。
