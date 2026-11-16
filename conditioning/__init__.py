"""控制视频（路线图步骤 5）：把采集的真值整理成条件视频生成模型（Cosmos Transfer 一类）需要的控制信号。

模块划分：
    controls.py  纯计算（NumPy + OpenCV，不 import carla）：深度 / 语义 / 实例 / 边缘 / 模糊控制图，及其反函数
    video.py     mp4 读写（imageio-ffmpeg 自带的 ffmpeg，libx264）
    export.py    一段 sequence → 控制目录（几段 mp4 + manifest.json + 模型输入模板）
    check.py     压缩损失检查与帧对齐检查
    jobs.py      Cosmos Transfer2.5 推理任务包（步骤 6）：选 93 帧窗口、提示词、官方格式的 spec、job.json 帧号映射
"""
