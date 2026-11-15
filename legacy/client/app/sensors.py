# app/sensors.py
# -*- coding: utf-8 -*-
import numpy as np
import carla

class SensorHub:
    def __init__(self, world, bp_lib, ego, cfg, lock):
        self.world = world
        self.bp = bp_lib
        self.ego = ego
        self.cfg = cfg
        self.lock = lock
        self.cache = {"rgb": {}, "inst": {}, "depth": {}, "lidar": {}}
        self.sensors = {}
        self._keep = 8  # 每路最多保留最近 N 帧

    def _prune(self, d: dict):
        if len(d) > self._keep:
            for k in sorted(list(d.keys()))[:-self._keep]:
                d.pop(k, None)

    # ---------- 相机（RGB / Instance / Depth） ----------
    def spawn_rgb_inst_depth(self):
        cam_rel = carla.Transform(carla.Location(x=1.5, z=2.2))

        # RGB
        rbp = self.bp.find("sensor.camera.rgb")
        for k, v in [
            ("image_size_x", self.cfg.width),
            ("image_size_y", self.cfg.height),
            ("fov", self.cfg.fov),
            ("sensor_tick", str(self.cfg.sensor_tick)),  # 固定 0.05s (20Hz)
        ]:
            rbp.set_attribute(k, str(v))
        rgb = self.world.spawn_actor(rbp, cam_rel, attach_to=self.ego)
        self.sensors["rgb"] = rgb

        # Instance Segmentation（Raw）
        ibp = self.bp.find("sensor.camera.instance_segmentation")
        for k, v in [
            ("image_size_x", self.cfg.width),
            ("image_size_y", self.cfg.height),
            ("fov", self.cfg.fov),
            ("sensor_tick", str(self.cfg.sensor_tick)),
        ]:
            ibp.set_attribute(k, str(v))
        inst = self.world.spawn_actor(ibp, cam_rel, attach_to=self.ego)
        self.sensors["inst"] = inst

        # Depth
        dbp = self.bp.find("sensor.camera.depth")
        for k, v in [
            ("image_size_x", self.cfg.width),
            ("image_size_y", self.cfg.height),
            ("fov", self.cfg.fov),
            ("sensor_tick", str(self.cfg.sensor_tick)),
        ]:
            dbp.set_attribute(k, str(v))
        depth = self.world.spawn_actor(dbp, cam_rel, attach_to=self.ego)
        self.sensors["depth"] = depth

        # 回调
        def _on_rgb(img: carla.Image):
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
            with self.lock:
                self.cache["rgb"][img.frame] = arr
                self._prune(self.cache["rgb"])

        def _on_inst(img: carla.Image):
            img.convert(carla.ColorConverter.Raw)
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
            with self.lock:
                self.cache["inst"][img.frame] = arr
                self._prune(self.cache["inst"])

        def _on_depth(img: carla.Image):
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
            with self.lock:
                self.cache["depth"][img.frame] = arr
                self._prune(self.cache["depth"])

        rgb.listen(_on_rgb)
        inst.listen(_on_inst)
        depth.listen(_on_depth)
        return self.sensors

    # ---------- 语义 LiDAR（3D） ----------
    def spawn_semantic_lidar(self):
        bp = self.bp.find('sensor.lidar.ray_cast_semantic')
        # 配置（20Hz 固定）
        bp.set_attribute('channels', '64')
        bp.set_attribute('points_per_second', '1200000')  # 1.2M pts/s
        bp.set_attribute('rotation_frequency', '20')       # 固定 20Hz
        bp.set_attribute('range', str(float(getattr(self.cfg, "max_det_dist_m", 100.0))))
        bp.set_attribute('upper_fov', '10.0')
        bp.set_attribute('lower_fov', '-30.0')

        lidar = self.world.spawn_actor(
            bp,
            carla.Transform(carla.Location(x=0.0, z=2.0)),
            attach_to=self.ego
        )
        self.sensors['lidar'] = lidar
        self.cache['lidar'] = {}

        _dtype = np.dtype([
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('cos', 'f4'),
            ('obj_idx', 'i4'),   # int32
            ('obj_tag', 'u4'),   # uint32, 语义标签
        ])
        max_d2 = float(getattr(self.cfg, "max_det_dist_m", 100.0)) ** 2

        def _cb_sem_lidar(event: carla.SemanticLidarMeasurement):
            try:
                if event is None or len(event) == 0:
                    return
                raw = np.frombuffer(event.raw_data, dtype=_dtype)
                if raw.size == 0:
                    return

                xyz = np.stack([raw['x'], raw['y'], raw['z']], axis=1).astype(np.float32, copy=False)
                sem = raw['obj_tag'].astype(np.uint32, copy=False)
                inst = raw['obj_idx'].astype(np.int32, copy=False)

                # 球形半径预过滤（与 2D 最大距离一致）
                d2 = xyz[:, 0]**2 + xyz[:, 1]**2 + xyz[:, 2]**2
                keep = d2 <= max_d2
                if keep.any():
                    xyz = xyz[keep]; sem = sem[keep]; inst = inst[keep]
                else:
                    xyz = xyz[:0]; sem = sem[:0]; inst = inst[:0]

                with self.lock:
                    # 注意：这里不做左右裁剪，ROI 在 main.py 中统一完成
                    self.cache['lidar'][event.frame] = (xyz, sem, inst)
                    self._prune(self.cache['lidar'])

            except Exception as e:
                print("[LIDAR] parse error:", repr(e))

        lidar.listen(_cb_sem_lidar)
        return self.sensors

