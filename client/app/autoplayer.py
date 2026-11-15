# -*- coding: utf-8 -*-
import os, shutil, subprocess, signal

class AutoPlayer:
    def __init__(self, player="ffplay"):
        self.player = player
        self.ps = []

    def _has_display(self):
        return bool(os.environ.get("DISPLAY"))

    def _which(self, exe):
        return shutil.which(exe) is not None

    def start(self, urls, titles=None):
        if not self._has_display():
            print("[AutoPlay] 无图形显示环境，跳过自动播放。"); return
        if not self._which(self.player):
            print(f"[AutoPlay] 未找到播放器 {self.player}，跳过。"); return
        for i,url in enumerate(urls):
            title = titles[i] if titles and i<len(titles) else url
            if self.player == "ffplay":
                cmd = ["ffplay","-fflags","nobuffer","-flags","low_delay",
                       "-rtsp_transport","tcp","-nostats","-loglevel","quiet",
                       "-window_title", title, url]
            else:
                cmd = ["vlc","--no-video-title-show",url]
            try:
                p = subprocess.Popen(cmd)
                self.ps.append(p)
                print(f"[AutoPlay] launch {self.player}: {url}")
            except Exception as e:
                print(f"[AutoPlay] 启动失败: {e}")

    def stop_all(self):
        for p in self.ps:
            try: p.send_signal(signal.SIGTERM)
            except: pass
        for p in self.ps:
            try: p.wait(timeout=0.5)
            except: 
                try: p.kill()
                except: pass
        self.ps.clear()
