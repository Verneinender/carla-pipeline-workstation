# app/ros2_pub.py
# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray
import numpy as np
import struct
import math
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

SEM_LUT = np.array([
    [ 70,  70,  70],   # 0  Unknown
    [190, 153, 153],   # 1  Buildings
    [ 72,  0,  90],    # 2  Fences
    [220, 20,  60],    # 3  Other
    [153, 153, 153],   # 4  Pedestrians
    [157, 234, 50],    # 5  Poles
    [128, 64,  128],   # 6  RoadLines
    [244, 35,  232],   # 7  Roads
    [107, 142, 35],    # 8  Sidewalks
    [  0, 0,   142],   # 9  Vegetation
    [  0, 0,   230],   # 10 Vehicles
    [119, 11,  32],    # 11 Walls
    [ 70, 130, 180],   # 12 TrafficSigns
    [220, 220, 0],     # 13 Sky
    [140, 140, 200],   # 14 Ground
    [ 80, 80,  80],    # 15 Bridge
    [ 98,  0,  70],    # 16 RailTrack
    [ 0,  60, 100],    # 17 GuardRail
    [ 0,  0,  142],    # 18 TrafficLight
    [ 60,  0,  100],   # 19 Static
    [ 0,  0,  90],     # 20 Dynamic
    [ 0,  0,  230],    # 21 Water
    [119,11,  32],     # 22 Terrain
], dtype=np.uint8)

def pack_pointcloud_sem(xyz: np.ndarray, sem: np.ndarray):
    """打出带 RGB + intensity 的点云；intensity 用距离归一化，RGB 用语义 LUT。"""
    if xyz is None or xyz.size == 0:
        return b""
    if sem is None or sem.size != xyz.shape[0]:
        sem = np.zeros((xyz.shape[0],), np.uint8)
    # intensity: 距离归一化到 [0,1]
    d = np.linalg.norm(xyz, axis=1)
    if d.max() <= 1e-6:
        inten = np.zeros_like(d, dtype=np.float32)
    else:
        inten = (d / d.max()).astype(np.float32)

    rgb = SEM_LUT[(sem.astype(np.int32) % len(SEM_LUT))]  # (N,3) uint8
    # 打包为 PointCloud2 fields: x,y,z,float32; intensity float32; rgb uint32
    N = xyz.shape[0]
    out = np.zeros(N, dtype=[
        ('x','<f4'), ('y','<f4'), ('z','<f4'),
        ('intensity','<f4'), ('rgb','<u4')
    ])
    out['x'] = xyz[:,0]; out['y'] = xyz[:,1]; out['z'] = xyz[:,2]
    out['intensity'] = inten
    # rgb pack -> uint32
    out['rgb'] = (rgb[:,0].astype(np.uint32) << 16) | (rgb[:,1].astype(np.uint32) << 8) | (rgb[:,2].astype(np.uint32))
    return out.tobytes()

def make_pc2(header: Header, xyz: np.ndarray, sem: np.ndarray):
    data = pack_pointcloud_sem(xyz, sem)
    fields = [
        PointField(name='x', offset=0,  datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4,  datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8,  datatype=PointField.FLOAT32, count=1),
        PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=16, datatype=PointField.UINT32, count=1),
    ]
    pc = PointCloud2(
        header=header,
        height=1, width=(0 if len(data)==0 else int(len(data)//20)),
        is_dense=False, is_bigendian=False,
        fields=fields,
        point_step=20, row_step=(0 if len(data)==0 else int(len(data))),
        data=data
    )
    return pc

def box_marker(b, mid: int, frame_id="base_link"):
    m = Marker()
    m.header.frame_id = frame_id
    m.ns = "carla_boxes"
    m.id = int(mid)
    m.type = Marker.CUBE
    m.action = Marker.ADD
    cx, cy, cz = b["center"]
    sx, sy, sz = b["size"]
    m.pose.position.x = float(cx)
    m.pose.position.y = float(cy)
    m.pose.position.z = float(cz)
    # yaw about Z
    yaw = float(b["yaw"])
    qz = math.sin(yaw*0.5)
    qw = math.cos(yaw*0.5)
    m.pose.orientation.z = qz
    m.pose.orientation.w = qw
    m.scale.x = float(sx)
    m.scale.y = float(sy)
    m.scale.z = float(sz)
    m.color.r = 0.0; m.color.g = 1.0; m.color.b = 0.0; m.color.a = 0.6
    m.lifetime.sec = 0; m.lifetime.nanosec = 0  # 持续，配合 DELETEALL 清理
    return m

class Ros2Pub(Node):
    def __init__(self):
        super().__init__("carla_embedded_pub")
        self.pub_pc = self.create_publisher(PointCloud2, "/carla/points", 10)
        self.pub_box = self.create_publisher(MarkerArray, "/carla/boxes", 10)
        self.br = TransformBroadcaster(self)

    def pub_tf_base_link(self, t_xyz, yaw, parent_frame="map", child_frame="base_link", max_hz=30.0):
        # 直接无频率限制（外部循环已控制 tick）
        tx, ty, tz = t_xyz
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = parent_frame
        tf.child_frame_id = child_frame
        tf.transform.translation.x = float(tx)
        tf.transform.translation.y = float(ty)
        tf.transform.translation.z = float(tz)
        qz = math.sin(yaw*0.5); qw = math.cos(yaw*0.5)
        tf.transform.rotation.z = qz; tf.transform.rotation.w = qw
        self.br.sendTransform(tf)

    def pub_pointcloud_sem(self, xyz, sem, frame_id="base_link"):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = frame_id
        self.pub_pc.publish(make_pc2(header, xyz, sem))

    def pub_boxes(self, boxes, frame_id="base_link"):
        arr = MarkerArray()
        # 先清历史
        mdel = Marker()
        mdel.action = Marker.DELETEALL
        arr.markers.append(mdel)
        # 再添加当帧
        for i, b in enumerate(boxes or []):
            arr.markers.append(box_marker(b, mid=i, frame_id=frame_id))
        self.pub_box.publish(arr)

# 外部使用的启动/停止
def ros2_start():
    rclpy.init(args=None)
    node = Ros2Pub()
    return node

def ros2_stop(node: Ros2Pub):
    try:
        node.destroy_node()
    except Exception:
        pass
    rclpy.shutdown()

