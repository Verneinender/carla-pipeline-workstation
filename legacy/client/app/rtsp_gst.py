# app/rtsp_gst.py
# -*- coding: utf-8 -*-
"""
改动要点：
- 每个订阅独立管线：factory.set_shared(False)
- appsrc 后添加丢帧队列：queue leaky=downstream max-size-buffers=1
- x264enc：tune=zerolatency speed-preset=veryfast bframes=0 key-int-max=2*fps
- 服务器地址默认 127.0.0.1（不要 0.0.0.0）
"""

import os
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstRtspServer', '1.0')
from gi.repository import Gst, GstRtspServer, GLib
import threading
import numpy as np

# 基本环境
os.environ.setdefault("GST_DEBUG", "0")
os.environ.setdefault("GST_REGISTRY_FORK", "no")
os.environ.setdefault("GST_DISABLE_SEGFAULT_HANDLER", "1")

Gst.init(None)


class _RGBFactory(GstRtspServer.RTSPMediaFactory):
    def __init__(self, width, height, fps, encoder='x264enc', bitrate_kbps=4000):
        super(_RGBFactory, self).__init__()
        self.width  = int(width)
        self.height = int(height)
        self.fps    = int(fps)
        self.encoder = str(encoder) if encoder else 'x264enc'
        self.bitrate_kbps = int(bitrate_kbps) if bitrate_kbps is not None else 4000
        self.appsrc = None

        enc = self.encoder
        br  = self.bitrate_kbps
        keyint = max(1, self.fps * 2)

        if enc == 'x264enc':
            # 低延迟 + 去掉 B 帧
            enc_args = (
                f"{enc} tune=zerolatency speed-preset=veryfast "
                f"bitrate={br} key-int-max={keyint} bframes=0"
            )
        else:
            enc_args = f"{enc} bitrate={br}"

        # 关键：appsrc 后立刻接 queue（丢旧帧、队列长度 1），避免背压
        launch = (
            f"( appsrc name=appsrc is-live=true do-timestamp=true format=time "
            f"caps=video/x-raw,format=BGR,width={self.width},height={self.height},framerate={self.fps}/1 "
            f"! queue leaky=downstream max-size-buffers=1 max-size-time=0 max-size-bytes=0 "
            f"! videoconvert "
            f"! {enc_args} "
            f"! video/x-h264,stream-format=byte-stream,alignment=au,profile=high "
            f"! rtph264pay name=pay0 pt=96 config-interval=1 )"
        )
        self.set_launch(launch)
        self.set_latency(0)

    def do_configure(self, rtsp_media):
        pipeline = rtsp_media.get_element()
        appsrc = pipeline.get_by_name("appsrc")
        self.appsrc = appsrc
        # 不阻塞下游；限制缓存，必要时丢帧
        self.appsrc.set_property("block", False)
        self.appsrc.set_property("max-bytes", 2 * self.width * self.height * 3)  # ~ 两帧 BGR


class RtspGstServer:
    """
    用法：
        srv = RtspGstServer(width, height, fps, base_port=8554, address="127.0.0.1",
                            encoder='x264enc', bitrate_kbps=4000)
        srv.add_path("/rgb_vis"); srv.add_path("/inst_vis"); srv.add_path("/rgb")
        srv.push("/rgb", bgr_frame)  # bgr_frame: HxWx3, uint8
        srv.close()
    """
    def __init__(self, width:int, height:int, fps:int,
                 base_port:int=8554, address:str="127.0.0.1",
                 encoder:str='x264enc', bitrate_kbps:int=4000):
        self.width  = int(width)
        self.height = int(height)
        self.fps    = int(fps)
        self.port   = int(base_port)
        self.addr   = str(address)
        self.encoder = str(encoder) if encoder else 'x264enc'
        self.bitrate_kbps = int(bitrate_kbps) if bitrate_kbps is not None else 4000

        self.server = GstRtspServer.RTSPServer.new()
        # 不要用 0.0.0.0（客户端会把 SDP 的 c=IN IP4 0.0.0.0 当成目的地址）
        self.server.props.address = self.addr
        self.server.props.service = str(self.port)

        self.mounts = self.server.get_mount_points()
        self.factories = {}

        self.loop = GLib.MainLoop()
        self.th = threading.Thread(target=self.loop.run, daemon=True)
        self.th.start()

        self.server.attach(None)
        print(f"[RTSP-GST] server at rtsp://{self.addr}:{self.port}")

    def add_path(self, path:str):
        if not path.startswith("/"):
            path = "/" + path
        if path in self.factories:
            return
        factory = _RGBFactory(self.width, self.height, self.fps,
                              encoder=self.encoder, bitrate_kbps=self.bitrate_kbps)
        # 每个订阅独立管线（稳）
        factory.set_shared(False)
        self.mounts.add_factory(path, factory)
        self.factories[path] = factory
        print(f"[RTSP-GST] path ready: rtsp://{self.addr}:{self.port}{path}")

    def push(self, path:str, bgr_frame: np.ndarray):
        if not path.startswith("/"):
            path = "/" + path
        fac = self.factories.get(path)
        if fac is None or fac.appsrc is None:
            return
        if bgr_frame is None or bgr_frame.shape[:2] != (self.height, self.width):
            return
        buf = Gst.Buffer.new_allocate(None, bgr_frame.size, None)
        try:
            buf.fill(0, memoryview(bgr_frame).tobytes())
        except Exception:
            buf.fill(0, bgr_frame.tobytes())
        fac.appsrc.emit("push-buffer", buf)

    def close(self):
        try:
            for fac in self.factories.values():
                if fac.appsrc is not None:
                    try:
                        fac.appsrc.emit("end-of-stream")
                    except Exception:
                        pass
        except Exception:
            pass
        try:
            self.loop.quit()
        except Exception:
            pass

