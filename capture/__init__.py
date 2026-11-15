"""采集与真值生成。

模块划分：
    geometry.py  纯数学：坐标变换、相机投影、包围盒（不依赖 CARLA，可单独测试）
    decode.py    CARLA 传感器图像的像素解码
    classes.py   统一的类别定义
    labels.py    由 actor 状态生成 2D / 3D 真值
"""
