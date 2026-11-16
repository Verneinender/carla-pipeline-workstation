"""mp4 的写入与读取（imageio-ffmpeg 自带的静态 ffmpeg，含 libx264）。只做文件 I/O，不做任何控制信号的计算。

几个编码上的决定（数字见 conditioning/check.py 的检查结果和步骤 5 的报告）：

1. 编码器 libx264，像素格式默认 yuv420p。
   yuv420p 是兼容性最好的格式：几乎所有解码器（浏览器、OpenCV、PyAV、decord、torchvision）都支持；
   官方 carla_cosmos_gen.py 和 Cosmos 的示例视频也都是 yuv420p。代价是"色度降采样"：
   亮度 Y 每个像素一个值，两个色度 U、V 每 2×2 像素只存一个值。对灰度图（深度、边缘）没有影响，
   因为灰度图的 U、V 处处相同；对彩色分割图，两种颜色交界处 2×2 块里的色度被平均，边界一像素宽的
   区域颜色会被"染"成两种颜色之间的中间色，最近颜色反查就可能判错——小目标（远处行人、杆）边界占比大，
   受影响最明显。这是 yuv420p 本身造成的，crf=0 也消除不了；要彻底避免得用 yuv444p（兼容性差，
   x264 无损还要 High 4:4:4 Predictive profile，很多硬件解码器不支持）。

2. 质量用 crf（Constant Rate Factor）：0 是（YUV 域内）无损，数值越大越模糊、文件越小，18 左右通常认为
   "看不出区别"，23 是 x264 默认值。注意 crf=0 只在 YUV 域无损，RGB → YUV 的取整和色度降采样仍然有损。

3. 颜色矩阵：显式标注 BT.601（smpte170m，limited range），并且按 BT.601 转换。
   ffmpeg 默认就按 BT.601 把 RGB 转成 YUV；文件若不标注，有些解码器会按"高清默认 BT.709"去猜，解回来颜色整体偏移。
   反过来若改用 BT.709 转换并标注，实测 OpenCV 的 VideoCapture 无视标注、仍按 601 解，误差反而变大
   （crf=0、yuv444p 的语义图平均绝对差 0.39 → 4.4）。所以选"按 601 转、标注 601"：
   实测 OpenCV 与按标注解码的 ffmpeg 读出来完全相同。

4. 输入像素格式用 rgb24（在 Python 里把 BGR 翻转成 RGB 再交给 ffmpeg），不用 bgr24。实测（imageio-ffmpeg 自带的
   ffmpeg 9.0.2，crf=0、yuv420p，一条 0–255 的灰度渐变）：bgr24 输入往返的平均绝对差 2.79、最大 5，而且灰度图解码出来
   R、G、B 不相等（说明转换时色度就没算准）；rgb24 输入是 0.49、最大 1。加 -sws_flags accurate_rnd+full_chroma_int
   没有改善，换输入格式立刻改善，推测是 swscale 对 bgr24 走了一条低精度的快速路径。读回时用 bgr24 或 rgb24 结果相同。

5. 不让 imageio-ffmpeg 自动把尺寸凑成 16 的倍数（macro_block_size=1）：它会悄悄缩放画面，破坏像素对齐。
   yuv420p 要求宽高为偶数，不满足时直接报错。
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterable, Iterator, Optional, Sequence

import numpy as np

DEFAULT_CODEC = "libx264"
DEFAULT_PIX_FMT = "yuv420p"
DEFAULT_PRESET = "medium"
# 默认 crf 的依据见 conditioning/check.py 与报告：crf 12 时语义类别像素正确率与无损（crf 0）几乎相同，文件约为无损的 1/3
DEFAULT_CRF = 12
# 与上面第 3 条对应的 ffmpeg 参数：只标注，不改变转换矩阵（ffmpeg 的默认转换就是 BT.601 limited）
_COLOR_TAGS = ["-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m",
               "-color_range", "tv"]


def _ffmpeg():
    # 延迟 import：只有真正读写视频时才需要这个包，纯计算的单元测试不受影响
    import imageio_ffmpeg
    return imageio_ffmpeg


def encoding_params(fps: float, crf: int = DEFAULT_CRF, preset: str = DEFAULT_PRESET,
                    pix_fmt: str = DEFAULT_PIX_FMT, codec: str = DEFAULT_CODEC) -> Dict[str, Any]:
    """一个视频的全部编码参数，写进 manifest，便于事后复现和比较。"""
    return {"codec": codec, "crf": int(crf), "preset": preset, "pix_fmt": pix_fmt, "fps": float(fps),
            "color": "bt601 (smpte170m), limited range, tagged"}


class VideoWriter:
    """逐帧写 mp4。帧是 H×W×3（BGR）或 H×W（灰度）的 uint8；所有帧尺寸必须相同。

    用法：
        with VideoWriter(path, fps=20, crf=12) as w:
            for img in frames:
                w.write(img)
    """

    def __init__(self, path: str, fps: float, crf: int = DEFAULT_CRF, preset: str = DEFAULT_PRESET,
                 pix_fmt: str = DEFAULT_PIX_FMT, codec: str = DEFAULT_CODEC):
        self.path = path
        self.params = encoding_params(fps, crf, preset, pix_fmt, codec)
        self._gen = None
        self._size = None
        self.frames_written = 0

    def _open(self, w: int, h: int) -> None:
        if self.params["pix_fmt"] == "yuv420p" and (w % 2 or h % 2):
            raise ValueError(f"yuv420p 要求宽高为偶数，得到 {w}×{h}")
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._size = (w, h)
        self._gen = _ffmpeg().write_frames(
            self.path, (w, h), pix_fmt_in="rgb24", pix_fmt_out=self.params["pix_fmt"], fps=self.params["fps"],
            codec=self.params["codec"], quality=None, bitrate=None, macro_block_size=1, ffmpeg_log_level="error",
            output_params=["-crf", str(self.params["crf"]), "-preset", self.params["preset"]] + _COLOR_TAGS,
        )
        self._gen.send(None)   # imageio-ffmpeg 的生成器要先"启动"一次才接收帧

    def write(self, img: np.ndarray) -> None:
        if img.dtype != np.uint8:
            raise TypeError(f"帧必须是 uint8，得到 {img.dtype}")
        if img.ndim == 2:      # 灰度图复制成三通道：控制视频统一是三通道（官方脚本也是这样存深度和边缘）
            img = np.repeat(img[..., None], 3, axis=2)
        h, w = img.shape[:2]
        if self._gen is None:
            self._open(w, h)
        elif (w, h) != self._size:
            raise ValueError(f"帧尺寸 {w}×{h} 与第一帧 {self._size} 不同")
        # 以 RGB 顺序交给 ffmpeg（见模块说明第 4 条）：本机 ffmpeg 的 bgr24 → yuv420p 转换明显更不精确
        self._gen.send(np.ascontiguousarray(img[..., ::-1]))
        self.frames_written += 1

    def close(self) -> None:
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_video(path: str, frames: Iterable[np.ndarray], fps: float, **kwargs) -> Dict[str, Any]:
    """一次写完一串帧，返回编码参数（含帧数）。"""
    with VideoWriter(path, fps, **kwargs) as w:
        for img in frames:
            w.write(img)
    return dict(w.params, frames=w.frames_written)


def read_video(path: str, indices: Optional[Sequence[int]] = None) -> Iterator[np.ndarray]:
    """逐帧解码 mp4，产出 H×W×3 的 uint8（BGR）。indices 给定时只产出这些帧（仍按顺序解码，跳过其余帧）。"""
    wanted = None if indices is None else set(int(i) for i in indices)
    gen = _ffmpeg().read_frames(path, pix_fmt="bgr24")
    meta = next(gen)
    w, h = meta["size"]
    try:
        for k, buf in enumerate(gen):
            if wanted is not None:
                if k not in wanted:
                    continue
                wanted.discard(k)
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
            if wanted is not None and not wanted:
                break
    finally:
        gen.close()


def video_info(path: str) -> Dict[str, Any]:
    """视频的基本信息：帧数（实际解码数出来的，不信容器里的估计值）、分辨率、帧率、编码、像素格式、文件大小。"""
    ff = _ffmpeg()
    gen = ff.read_frames(path, pix_fmt="gray")
    meta = next(gen)
    gen.close()
    n_frames, duration_s = ff.count_frames_and_secs(path)
    return {
        "frames": int(n_frames),
        "width": int(meta["size"][0]),
        "height": int(meta["size"][1]),
        "fps": float(meta["fps"]),
        "codec": meta.get("codec"),
        "pix_fmt": meta.get("pix_fmt"),
        "duration_s": float(duration_s),
        "bytes": os.path.getsize(path),
    }
