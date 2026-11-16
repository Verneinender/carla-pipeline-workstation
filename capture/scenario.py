"""在采集循环里执行 OpenSCENARIO（.xosc）脚本化场景。

为什么要有这个模块：
  随机交通（Traffic Manager）适合"量大、多样"，但做不出"前车在第 3 秒急刹""行人在自车 30 米处横穿"
  这种精确定义的危险情形。OpenSCENARIO 是描述这类情形的行业标准格式，CARLA 官方的
  ScenarioRunner（下称 SR）能执行它。

为什么把 SR 当"库"用，而不是直接运行它的 scenario_runner.py：
  scenario_runner.py 自己掌握仿真循环（自己 tick、自己等时间），而我们的采集循环必须掌握 tick：
  每一步之后要等齐所有传感器的同一帧数据、算真值、写盘。所以这里只借用 SR 的两样东西：
  .xosc 的解析器（OpenScenarioConfiguration）和行为树（OpenScenario.scenario_tree），
  每帧由我们调用一次 tick_once()。可行性实验证实：这样跑同一个 .xosc 两次，所有实体的位置差为 0。

本模块分两部分：
  1. 纯函数（不 import carla、不 import srunner）：解析 .xosc 的实体声明顺序和地图名、分配 track_id、
     读旁注文件、算哈希。可以不开服务器做单元测试。
  2. ScenarioSession：与 CARLA / SR 打交道的部分。srunner 只在用到时才 import（延迟导入），
     所以没装 SR 的机器上 `import capture.recorder` 和原来的随机交通采集照样能用。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 场景里自车的约定名字。OpenSCENARIO 本身不规定自车叫什么，SR 判断自车用的是
# Vehicle 的 Property type=ego_vehicle；但 CARLA 生态（agents、SR 的 get_hero_actor）都默认叫 hero。
EGO_ROLE = "hero"


class ScenarioError(RuntimeError):
    """场景文件或 ScenarioRunner 环境有问题。"""


# ==========================================================================
# 第一部分：纯函数
# ==========================================================================
@dataclass(frozen=True)
class XoscEntity:
    """.xosc 里 <Entities> 下声明的一个 ScenarioObject。"""
    name: str                    # ScenarioObject 的 name；SR 把它写进 actor 的 role_name 属性
    kind: str                    # vehicle / pedestrian / misc / catalog（引用了目录，类型要查目录才知道）
    model: Optional[str]         # 蓝图名，例如 vehicle.tesla.model3；目录引用时为 None
    is_ego: bool                 # Vehicle 的 Properties 里有 type=ego_vehicle（与 SR 的判断规则相同）


@dataclass(frozen=True)
class XoscSummary:
    """从 .xosc 里读出的、采集需要预先知道的信息。"""
    map_name: Optional[str]                  # 最后一个 LogicFile 的 filepath（SR 也用最后一个）
    entities: Tuple[XoscEntity, ...]         # 按文件里的声明顺序
    description: Optional[str]               # FileHeader 的 description，SR 用它作场景名
    init_environment_actions: int            # Init 里的 EnvironmentAction 个数
    story_environment_actions: int           # Story 里（运行中触发）的 EnvironmentAction 个数

    @property
    def ego(self) -> XoscEntity:
        egos = [e for e in self.entities if e.is_ego]
        if len(egos) != 1:
            raise ScenarioError(f"场景里应当恰好有一个自车（Vehicle 的 Property type=ego_vehicle），实际 {len(egos)} 个")
        return egos[0]


def _local(tag: str) -> str:
    """去掉 XML 命名空间前缀：{ns}Vehicle → Vehicle。有的生成器会给根元素加命名空间。"""
    return tag.rsplit("}", 1)[-1]


def _child(element: ET.Element, name: str) -> Optional[ET.Element]:
    for c in element:
        if _local(c.tag) == name:
            return c
    return None


def _iter(element: ET.Element, name: str):
    """按文档顺序遍历所有名为 name 的后代元素（忽略命名空间）。"""
    for e in element.iter():
        if _local(e.tag) == name:
            yield e


def parse_xosc_text(text: str) -> XoscSummary:
    """解析 .xosc 文本，只读采集需要的几项。只用标准库 xml，不做 XSD 校验（校验交给 SR）。

    为什么自己再解析一遍，而不是用 SR 解析后的结果：
      - 实体的声明顺序是 track_id 的依据，必须确定。SR 生成 actor 用的是批量命令
        （handle_actor_batch），返回的 actor 顺序没有保证；而文件里的声明顺序是固定的。
      - 连接服务器之前就要知道地图名，以便检查配置、先加载好地图。
      - 不依赖 SR，单元测试不需要装 SR。
    """
    root = ET.fromstring(text)
    map_name = None
    road_network = _child(root, "RoadNetwork")
    if road_network is not None:
        for logic in road_network:
            if _local(logic.tag) == "LogicFile":
                map_name = logic.attrib.get("filepath")      # 规范允许多个，SR 用最后一个，这里保持一致

    entities: List[XoscEntity] = []
    entities_node = _child(root, "Entities")
    for obj in (entities_node if entities_node is not None else []):
        if _local(obj.tag) != "ScenarioObject":
            continue
        name = obj.attrib.get("name")
        if not name:
            raise ScenarioError("ScenarioObject 缺少 name 属性")
        kind, model, is_ego = "catalog", None, False
        for c in obj:
            tag = _local(c.tag)
            if tag == "Vehicle":
                kind, model = "vehicle", c.attrib.get("name")
                # SR 的规则（openscenario_configuration._extract_vehicle_information）：
                # Properties 里 name=type、value=ego_vehicle 的车是自车
                for prop in _iter(c, "Property"):
                    if prop.attrib.get("name") == "type" and prop.attrib.get("value") == "ego_vehicle":
                        is_ego = True
            elif tag == "Pedestrian":
                # SR 读的是 model 属性（没有时退回 name）
                kind, model = "pedestrian", c.attrib.get("model") or c.attrib.get("name")
            elif tag == "MiscObject":
                kind, model = "misc", c.attrib.get("name")
        entities.append(XoscEntity(name=name, kind=kind, model=model, is_ego=is_ego))
    names = [e.name for e in entities]
    if len(set(names)) != len(names):
        raise ScenarioError(f"实体名重复：{names}。SR 用实体名作 role_name，必须唯一")

    init_env = story_env = 0
    storyboard = _child(root, "Storyboard")
    if storyboard is not None:
        init = _child(storyboard, "Init")
        init_env = sum(1 for _ in _iter(init, "EnvironmentAction")) if init is not None else 0
        story_env = sum(1 for _ in _iter(storyboard, "EnvironmentAction")) - init_env

    header = _child(root, "FileHeader")
    return XoscSummary(map_name=map_name, entities=tuple(entities),
                       description=None if header is None else header.attrib.get("description"),
                       init_environment_actions=init_env, story_environment_actions=story_env)


def parse_xosc_file(path: str) -> XoscSummary:
    with open(path, encoding="utf-8") as f:
        return parse_xosc_text(f.read())


def assign_track_ids(summary: XoscSummary) -> Dict[str, int]:
    """实体名 → track_id。自车为 0，其余实体按 .xosc 里的声明顺序从 1 开始。

    与随机交通模式的规则一致（自车 0，其他按"确定的顺序"编号），只是顺序的来源从
    "按种子生成的顺序"换成了"文件里的声明顺序"。同一个 .xosc 的两次采集、不同天气的采集里，
    同一个实体的 track_id 因此相同，可以跨运行配对。
    """
    ego = summary.ego
    ids = {ego.name: 0}
    for entity in summary.entities:
        if entity.name != ego.name:
            ids[entity.name] = len(ids)
    return ids


def check_map(cfg_map: str, xosc_map: Optional[str]) -> None:
    """检查配置里的地图与 .xosc 的 LogicFile 是否一致；不一致就报错，让用户改配置。

    为什么不悄悄换成 .xosc 的地图：配置文件要能完整说明"这段数据是怎么来的"，
    配置写 A 图、数据却是 B 图，比报错更糟。
    为什么必须严格相等：SR 的解析器发现"当前地图名 != LogicFile"时会自己 load_world，
    那会绕过我们的 setup_world（同步模式、天气、种子全部丢失）。
    """
    if not xosc_map:
        raise ScenarioError(".xosc 里没有 RoadNetwork/LogicFile，无法确定地图")
    if ".xodr" in xosc_map:
        raise ScenarioError(f".xosc 的 LogicFile 是 OpenDRIVE 文件（{xosc_map}）；第一版只支持 CARLA 自带地图名")
    short = cfg_map.rsplit("/", 1)[-1]
    if xosc_map != short:
        raise ScenarioError(f"配置里的地图是 {cfg_map}，而 .xosc 的 LogicFile 是 {xosc_map}。"
                            f"请把配置的 map 改成 {xosc_map}（采集不会悄悄换图）")


def load_sidecar(xosc_path: str) -> Optional[Dict[str, Any]]:
    """读与 .xosc 同名的 .json 旁注文件（场景生成器写的 name、params 等）；没有就返回 None。"""
    sidecar = os.path.splitext(xosc_path)[0] + ".json"
    if not os.path.isfile(sidecar):
        return None
    with open(sidecar, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str) -> str:
    """文件内容的 SHA-256。写进 meta.json：文件名可能被复用，哈希才能证明"用的是哪一份场景"。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# ==========================================================================
# 第二部分：ScenarioRunner 的导入与会话（需要 CARLA 服务器）
# ==========================================================================
def _sr_paths() -> Tuple[str, str]:
    """SR 和 CARLA agents 包所在的目录。可用环境变量覆盖。"""
    sr_root = os.path.expanduser(os.environ.get("SCENARIO_RUNNER_ROOT", "~/carla/scenario_runner"))
    carla_root = os.path.expanduser(os.environ.get("CARLA_ROOT", "~/carla/CARLA_0.9.16"))
    return sr_root, os.path.join(carla_root, "PythonAPI", "carla")


def ensure_scenario_runner_importable() -> None:
    """把 SR 和 CARLA 自带的 agents 包加进 sys.path；找不到时给出怎么安装的说明。

    为什么要 agents 包：SR 的控制器和原子行为大量 import agents.navigation.*（LocalPlanner 等），
    它随 CARLA 发行包一起提供（PythonAPI/carla/agents），但不在 pip 的 carla 包里。
    为什么追加到 sys.path 末尾而不是开头：避免这两个目录里的模块意外遮住环境里已装的同名包。
    """
    sr_root, agents_root = _sr_paths()
    problems = []
    if not os.path.isdir(os.path.join(sr_root, "srunner")):
        problems.append(f"找不到 ScenarioRunner：{sr_root}/srunner 不存在。安装："
                        f"git clone -b v0.9.16 https://github.com/carla-simulator/scenario_runner.git {sr_root}"
                        f"（或用环境变量 SCENARIO_RUNNER_ROOT 指向已有的克隆）")
    if not os.path.isdir(os.path.join(agents_root, "agents")):
        problems.append(f"找不到 CARLA 的 agents 包：{agents_root}/agents 不存在。"
                        f"请用环境变量 CARLA_ROOT 指向 CARLA 0.9.16 的安装目录")
    if problems:
        raise ScenarioError("；".join(problems) + "。SR 的 Python 依赖见 environment.yml（py-trees==0.8.3 等）")
    for path in (sr_root, agents_root):
        if path not in sys.path:
            sys.path.append(path)


def seed_random_sources(seed: int) -> None:
    """第 1 步：固定场景模式额外引入的两个随机源。

    - SR 的 CarlaDataProvider 用一个类级别的 numpy RandomState 选蓝图和颜色，默认种子是固定的 2000。
      换成采集配置的 seed，"随机性由 seed 决定"这条规则才对场景模式也成立。
    - CARLA agents 的 LocalPlanner 在路口用全局的 random.choice 选方向，所以全局 random 也要设种子。
    随机交通模式不调用这个函数：那条路径用自己的 random.Random 实例，保持原样不变。
    """
    ensure_scenario_runner_importable()
    import numpy as np
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    random.seed(seed)
    CarlaDataProvider._rng = np.random.RandomState(seed)


def _config_weather_open_scenario_class():
    """返回 OpenScenario 的一个子类：除了不碰天气，其余与 SR 完全相同。

    为什么需要：实验发现，.xosc 里没有 EnvironmentAction 时，SR 的行为树会在第一次 tick 时
    把天气设成 carla.WeatherParameters() 的默认值（全 0，太阳高度 0°，画面像黄昏），覆盖掉
    我们按配置设好的天气。而我们的原则是"天气由采集配置决定"（同一个场景要能配多种天气）。

    做法：让 SR 根本不生成改天气的节点（而不是事后再改回来），两处：
      - _create_environment_behavior：SR 原本放两个一次性节点 ChangeWeather 和 ChangeRoadFriction，
        这里只保留路面摩擦。摩擦属于车辆动力学，是场景语义的一部分（与 SR 单独运行时一致），
        天气只影响外观，交给配置。
      - _create_weather_behavior：SR 原本放一个 OSCWeatherBehavior，持续把黑板上的天气写进世界
        （配合 UpdateWeather 做天气随时间变化），这里不要。
    Story 里运行中触发的 EnvironmentAction 仍会生成 ChangeWeather，所以 ScenarioSession.start
    遇到这种 .xosc 直接报错（parse_xosc_text 会数出来）。

    为什么写成函数：子类必须在 import srunner 之后才能定义，而 srunner 要延迟导入。
    """
    import py_trees
    from srunner.scenariomanager.scenarioatomics.atomic_behaviors import ChangeRoadFriction
    from srunner.scenarios.open_scenario import OpenScenario
    from srunner.tools.openscenario_parser import OpenScenarioParser, oneshot_with_check

    class ConfigWeatherOpenScenario(OpenScenario):
        def _create_environment_behavior(self):
            env_behavior = py_trees.composites.Parallel(
                policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL, name="EnvironmentBehavior")
            road_friction = ChangeRoadFriction(
                OpenScenarioParser.get_friction_from_env_action(self.config.init, self.config.catalogs))
            env_behavior.add_child(oneshot_with_check(variable_name="InitRoadFriction", behaviour=road_friction))
            return env_behavior

        def _create_weather_behavior(self):
            return None

    return ConfigWeatherOpenScenario


class ScenarioSession:
    """一次采集里的一个 OpenSCENARIO 场景：建立、逐帧推进、清理。

    用法（由 recorder.run_capture 调用）：
        seed_random_sources(seed)                       # 第 1 步，在 setup_world 之前
        world, tm = setup_world(...)                    # 第 2 步，我们自己搭世界
        session = ScenarioSession(xosc_path)
        ego = session.start(client, world, tm_port)     # 第 3–6 步
        ...（生成传感器等）
        session.begin()                                 # 第 7 步，场景时钟归零
        每帧：world.tick() → 读传感器、算真值 → status = session.tick(snapshot)
        session.close()                                 # 第 9 步
    """

    def __init__(self, xosc_path: str):
        self.xosc_path = os.path.abspath(xosc_path)
        self.summary = parse_xosc_file(self.xosc_path)
        self.track_ids_by_role = assign_track_ids(self.summary)
        self.config = None              # SR 的 OpenScenarioConfiguration
        self.scenario = None            # ConfigWeatherOpenScenario 实例
        self.tree = None                # scenario.scenario_tree（py_trees 的根节点）
        self.ego = None
        self._actors_by_role: Dict[str, Any] = {}
        self._world = None
        self._client = None
        self._preexisting_ids: set = set()
        self._status_cls = None

    # ---- 第 3–6 步 --------------------------------------------------------
    def start(self, client, world, tm_port: int):
        """把世界交给 SR、解析 .xosc、生成自车、建行为树。返回自车 actor。

        调用前必须已经：调用过 seed_random_sources；用 setup_world 加载好 .xosc 指定的地图并进入同步模式。
        """
        if self.summary.story_environment_actions:
            raise ScenarioError(f"{os.path.basename(self.xosc_path)} 的 Story 里有 "
                                f"{self.summary.story_environment_actions} 个 EnvironmentAction（运行中改天气）。"
                                f"天气由采集配置决定，第一版不支持这种场景")
        ensure_scenario_runner_importable()
        from srunner.scenarioconfigs.openscenario_configuration import OpenScenarioConfiguration
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        import py_trees
        self._status_cls = py_trees.common.Status
        self._client, self._world = client, world
        # 记下场景建立之前世界里已有的 actor（地图自带的红绿灯、观察者等）。
        # close() 时凡是之后新出现、还没被销毁的，都是场景留下的，一并清掉。
        self._preexisting_ids = {a.id for a in world.get_actors()}

        # 第 3 步：把我们搭好的世界交给 SR。
        # SR 的所有组件通过 CarlaDataProvider 这个全局单例拿 client / world / 地图。
        # set_world 会读取世界的 synchronous_mode，于是 SR 知道自己处在同步模式，
        # 不会自己去等时间、也不会自己 tick（tick 由我们掌握）。
        # set_traffic_manager_port：SR 的某些动作会把车交给 Traffic Manager，必须用我们设好种子的那个。
        CarlaDataProvider.set_client(client)
        CarlaDataProvider.set_world(world)
        CarlaDataProvider.set_traffic_manager_port(tm_port)
        world.tick()                       # 让 set_world 里读取的地图、actor 列表与服务器同步

        # 第 4 步：解析。会按 OpenSCENARIO.xsd 校验文件，并把 LanePosition 等位置换成 carla.Transform
        # （这一步需要地图，所以要在 set_world 之后）。地图名与当前世界不一致时它会自己 load_world，
        # 所以 recorder 事先用 check_map 保证了地图一致，这里只是双重确认。
        self.config = OpenScenarioConfiguration(self.xosc_path, client, {})
        if client.get_world().id != world.id:
            raise ScenarioError("SR 解析 .xosc 时重新加载了世界（地图名不一致？），同步模式与天气已丢失")

        # 第 5 步：生成自车。SR 的 OpenScenario 类只生成"其他实体"，自车在 scenario_runner.py 里另行生成，
        # 我们不用 scenario_runner.py，所以自己生成。用 request_new_actor 而不是 world.spawn_actor：
        # 这样自车会登记进 CarlaDataProvider 的 actor 池，SR 的条件判断（距离、速度）才能找到它，
        # cleanup() 时也会一并销毁。
        egos = []
        for e in self.config.ego_vehicles:
            egos.append(CarlaDataProvider.request_new_actor(e.model, e.transform, e.rolename,
                                                            color=e.color, actor_category=e.category))
        if len(egos) != 1:
            raise ScenarioError(f"SR 解析出 {len(egos)} 辆自车，采集只支持恰好一辆")
        self.ego = egos[0]
        world.tick()                       # 自车落到世界里，下面建场景时 SR 能查到它的位置

        # 第 6 步：建场景。构造函数里会生成其余实体（批量命令，内部会 tick 一次）并搭好行为树。
        # timeout 是 SR 自带的"超时就结束场景"节点，单位秒（场景时间）。设得很大，
        # 让采集配置的 duration_s 和 .xosc 自己的 StopTrigger 决定何时结束。
        scenario_cls = _config_weather_open_scenario_class()
        self.scenario = scenario_cls(world=world, ego_vehicles=egos, config=self.config,
                                     config_file=self.xosc_path, timeout=100000)
        self.tree = self.scenario.scenario_tree

        # 用 role_name 属性把 CARLA actor 对回实体名。不能按 other_actors 的顺序对：
        # 批量生成（handle_actor_batch）返回的顺序没有保证。
        for actor in egos + list(self.scenario.other_actors):
            role = actor.attributes.get("role_name")
            if role in self._actors_by_role:
                raise ScenarioError(f"两个 actor 的 role_name 都是 {role}")
            self._actors_by_role[role] = actor
        missing = [n for n in self.track_ids_by_role if n not in self._actors_by_role]
        unknown = [r for r in self._actors_by_role if r not in self.track_ids_by_role]
        if unknown:
            raise ScenarioError(f"SR 生成了 .xosc 里没有声明的实体：{unknown}")
        if self.summary.ego.name not in self._actors_by_role:
            raise ScenarioError(f"自车 {self.summary.ego.name} 没有生成出来")
        if missing:
            print(f"[scenario] 注意：这些实体没有生成 actor（例如被 DeleteEntityAction 删除）：{missing}")
        return self.ego

    # ---- 第 7 步 ----------------------------------------------------------
    def begin(self) -> None:
        """场景时钟归零。紧接着的第一次 world.tick() 之后，场景时间 = 一个步长。

        GameTime 是 SR 的全局时钟，SimulationTimeCondition（"第 3 秒刹车"）读的就是它。
        它只在我们调用 on_carla_tick 时前进；在这之前为生成传感器多做的 tick 不计入场景时间。
        """
        from srunner.scenariomanager.timer import GameTime
        GameTime.restart()

    # ---- 第 8 步（行为树部分） ---------------------------------------------
    def tick(self, snapshot) -> str:
        """在 world.tick() 之后调用：推进 SR 的时钟和数据缓存，再让行为树走一步。

        返回行为树根节点的状态名：RUNNING 表示场景进行中；SUCCESS / FAILURE 表示场景结束。
        行为树在这一步里给出的控制量（油门、刹车、目标速度）在下一次 world.tick() 才生效。
        场景结束后再调用不会推进行为树，只返回结束时的状态。
        """
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        from srunner.scenariomanager.timer import GameTime
        GameTime.on_carla_tick(snapshot.timestamp)     # 场景时间 += 步长
        CarlaDataProvider.on_carla_tick()              # 刷新 SR 缓存的各 actor 位置、速度
        status = self.tree.status
        if status in (self._status_cls.RUNNING, self._status_cls.INVALID):   # INVALID = 还没 tick 过
            self.tree.tick_once()
        return self.tree.status.name

    @property
    def scenario_time_s(self) -> float:
        from srunner.scenariomanager.timer import GameTime
        return GameTime.get_time()

    # ---- 实体 -------------------------------------------------------------
    @property
    def entities(self) -> List[Tuple[str, Any]]:
        """[(实体名, actor)]，按 .xosc 的声明顺序（即 track_id 顺序）；没有生成 actor 的实体被跳过。"""
        order = sorted(self.track_ids_by_role, key=self.track_ids_by_role.get)
        return [(role, self._actors_by_role[role]) for role in order if role in self._actors_by_role]

    @property
    def name(self) -> Optional[str]:
        return None if self.config is None else self.config.name

    # ---- 第 9 步 ----------------------------------------------------------
    def close(self) -> None:
        """清理场景留下的一切。start() 中途失败时也可以调用。

        顺序：终止行为树（会停掉 SR 的控制器）→ tick → SR 批量销毁它登记过的全部 actor（含自车）
        → tick 让销毁生效 → 再销毁 SR 没有登记、但由场景生成的 actor。
        最后两步"退出同步模式"由 recorder 在 finally 里做（与随机交通模式共用）。
        """
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
        world = self._world
        if self.scenario is not None:
            self.scenario.terminate()
        if world is not None:
            world.tick()
        CarlaDataProvider.cleanup()
        if world is not None:
            world.tick()
            # SR 的 ChangeRoadFriction 直接用 world.spawn_actor 生成一个 static.trigger.friction，
            # 不在 CarlaDataProvider 的 actor 池里，cleanup() 不管它。不清掉的话它会留在服务器里，
            # 下一次采集（即使重新加载地图前）还能看到。这里按"场景建立前不存在"的规则一并清掉，
            # 也能兜住 SR 将来可能新增的其他"漏登记" actor。
            leftovers = [a for a in world.get_actors() if a.id not in self._preexisting_ids]
            if leftovers:
                import carla
                self._client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in leftovers])
                world.tick()
        if self.scenario is not None:
            # BasicScenario.__del__ 会对 other_actors 再调一次 remove_all_actors；这些 actor 已经销毁，
            # 清空列表防止它在解释器退出时去操作已失效的对象。
            self.scenario.other_actors = []
