#!/usr/bin/env python3
"""步骤 0 的验收脚本：连上 CARLA，生成一辆车，让仿真走 5 秒，然后清理干净。

用法（先在另一个终端启动 CARLA 服务器）：
    conda activate carla
    python scripts/00_hello_carla.py

这个脚本很短，但包含了之后所有采集代码都会用到的四个概念，
每一段前面的注释解释了它在做什么。
"""
import carla


def main() -> None:
    # 1) 客户端与服务器 ---------------------------------------------------
    # CARLA 是"客户端-服务器"结构：CarlaUE4.sh 启动的是服务器，负责渲染和物理；
    # 这个 Python 进程是客户端，通过 TCP 端口 2000 发指令、收数据。
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)  # 服务器刚启动时响应慢，给足时间
    print("客户端库版本:", client.get_client_version())
    print("服务器版本  :", client.get_server_version())  # 两者必须一致

    # 2) World：服务器里当前加载的那个仿真世界 ------------------------------
    world = client.get_world()
    print("当前地图    :", world.get_map().name)

    # 3) 同步模式与固定步长 -------------------------------------------------
    # 默认是异步模式：服务器按自己的节奏跑，客户端慢了就会漏帧。
    # 采集数据要用同步模式：服务器每走一步都等客户端调用 world.tick()。
    # fixed_delta_seconds=0.05 表示每一步固定推进 0.05 秒仿真时间（20 Hz），
    # 与电脑实际跑得快慢无关——这是结果可复现的前提。
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    vehicle = None
    try:
        # 4) Blueprint 与 Actor --------------------------------------------
        # Blueprint 是"模板"（一种车型及其可调属性），Actor 是世界里的一个实例。
        # 生成 = 选一个模板 + 给一个位姿（Transform：位置 + 朝向）。
        blueprint = world.get_blueprint_library().find("vehicle.tesla.model3")
        spawn_point = world.get_map().get_spawn_points()[0]  # 地图预设的出生点
        vehicle = world.spawn_actor(blueprint, spawn_point)
        vehicle.set_autopilot(True)  # 交给 Traffic Manager 自动驾驶
        print("已生成车辆  : id =", vehicle.id)

        # 把观察视角移到车的上方，方便在 CARLA 窗口里看到它
        spectator = world.get_spectator()
        top_view = carla.Transform(
            spawn_point.location + carla.Location(z=30.0),
            carla.Rotation(pitch=-90.0),
        )
        spectator.set_transform(top_view)

        # 走 100 步 = 5 秒仿真时间
        for step in range(100):
            world.tick()
            if step % 20 == 0:
                loc = vehicle.get_location()
                speed = vehicle.get_velocity().length()  # m/s
                print(f"  t={step * 0.05:4.1f}s  位置=({loc.x:7.2f}, {loc.y:7.2f})  速度={speed:4.1f} m/s")
        print("完成。")
    finally:
        # 无论中途是否出错，都要销毁自己生成的 actor 并恢复原设置，
        # 否则服务器会停在同步模式里"卡住"，残留的车也会留在世界中。
        if vehicle is not None:
            vehicle.destroy()
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
