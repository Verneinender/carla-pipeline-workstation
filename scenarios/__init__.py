"""场景定义相关的代码（路线图步骤 4 起）。

OpenSCENARIO 用 OpenDRIVE 的道路坐标描述位置（哪条道路 road、哪条车道 lane、沿道路多少米 s），
所以这个包先提供一个小的 OpenDRIVE 读取模块：

    opendrive.py  解析 .xodr：参考线几何、车道段、车道宽度、路口；
                  把 (road, lane, s) 换算成世界坐标；为场景"选址"找合适的道路。
                  纯 Python + NumPy，不依赖 CARLA，可以单独做单元测试。

在它之上是场景生成与检查（同样不依赖 CARLA）：

    logical.py      三个逻辑场景（前车急刹、切入、行人横穿）：参数定义、合理性检查、
                    一维运动学预测、生成 OpenSCENARIO 1.0（.xosc）
    sampling.py     网格 / 拉丁超立方采样具体场景，覆盖率度量
    conformance.py  从采集数据里量出实际发生的值，与场景参数对比
    examples/       三个默认参数的例子文件，README 逐段讲解
"""
