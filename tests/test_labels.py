"""像素解码、类别映射和真值生成的单元测试。全部用合成数据，不需要启动 CARLA。"""
import math

import numpy as np
import pytest

from capture import geometry as geo
from capture.classes import CATEGORY_ID, category_from_tags
from capture.decode import decode_depth, decode_instance
from capture.labels import (ActorState, apply_motion_velocity, build_labels, label_completeness,
                            pedestrian_box_from_points)

W, H = 960, 540
K = geo.intrinsics(W, H, 90.0)
EGO = np.eye(4)
CAM = np.eye(4)  # 为了手算方便，相机就放在自车原点


def make_actor(actor_id, x, y, yaw_deg=0.0, category="car", extent=(2.3, 1.0, 0.75)):
    return ActorState(
        actor_id=actor_id, type_id=f"test.{category}", category=category,
        world_matrix=geo.transform_matrix((x, y, 0.0), (0.0, 0.0, yaw_deg)),
        bbox_matrix=np.eye(4), extent=np.array(extent), velocity=np.zeros(3),
    )


# ---------------------------------------------------------------- 解码 ----
def test_decode_depth_byte_order():
    px = np.zeros((1, 3, 4), np.uint8)       # 通道顺序 B, G, R, A
    px[0, 0] = (0, 0, 1, 255)                # 只有最低位 R = 1
    px[0, 1] = (0, 1, 0, 255)                # 中间位 G = 1
    px[0, 2] = (255, 255, 255, 255)          # 全满 = 量程上限
    d = decode_depth(px)[0]
    assert d[0] == pytest.approx(1000.0 / (256 ** 3 - 1), rel=1e-3)
    assert d[1] == pytest.approx(256 * 1000.0 / (256 ** 3 - 1), rel=1e-3)
    assert d[2] == pytest.approx(1000.0)


def test_decode_instance_byte_order():
    px = np.zeros((1, 2, 4), np.uint8)
    px[0, 0] = (0, 25, 18, 255)   # B=0, G=25, R=18 → 摩托车，actor 25
    px[0, 1] = (1, 44, 14, 255)   # B=1, G=44, R=14 → 轿车，actor 1*256 + 44 = 300
    tag, actor_id = decode_instance(px)
    assert tag.tolist() == [[18, 14]]
    assert actor_id.tolist() == [[25, 300]]


# ---------------------------------------------------------------- 类别 ----
def test_category_mapping():
    assert category_from_tags([18, 4]) == "motorcycle"   # 实测：两轮车带一个额外标签
    assert category_from_tags([19, 4]) == "bicycle"
    assert category_from_tags([12]) == "pedestrian"
    assert category_from_tags([], "walker.pedestrian.0001") == "pedestrian"
    assert category_from_tags([1], "static.prop.box") is None


# ------------------------------------------------------------ 真值生成 ----
def test_box3d_in_right_handed_ego_frame():
    # CARLA 坐标里：前方 20 m、右侧 3 m、车头向右偏 30°
    labels = build_labels([make_actor(7, 20.0, 3.0, yaw_deg=30.0)], EGO, CAM, K, W, H)
    box = labels[0]["box3d"]
    assert box["center"] == pytest.approx([20.0, -3.0, 0.0])     # 右手系：右侧是 -y
    assert box["size"] == pytest.approx([4.6, 2.0, 1.5])         # 全尺寸，不随遮挡变化
    assert box["yaw"] == pytest.approx(math.radians(-30.0))      # 右手系：向右转是负角
    assert labels[0]["distance"] == pytest.approx(math.hypot(20.0, 3.0))
    assert labels[0]["category_id"] == CATEGORY_ID["car"]


def test_ego_pose_is_removed():
    # 自车和目标一起平移、旋转，目标相对自车的位置不应该变
    world_shift = geo.transform_matrix((100.0, -50.0, 0.0), (0.0, 0.0, 90.0))
    actor = make_actor(7, 20.0, 3.0)
    actor.world_matrix = world_shift @ actor.world_matrix
    labels = build_labels([actor], world_shift, world_shift, K, W, H)
    assert labels[0]["box3d"]["center"] == pytest.approx([20.0, -3.0, 0.0], abs=1e-9)
    assert labels[0]["box3d"]["yaw"] == pytest.approx(0.0, abs=1e-9)


def test_visibility_from_instance_mask():
    actor = make_actor(7, 20.0, 0.0)
    tag = np.zeros((H, W), np.uint8)
    ids = np.zeros((H, W), np.int32)
    # 假设这辆车只露出左半边：一块 20 × 30 像素的区域
    tag[260:280, 455:485] = 14
    ids[260:280, 455:485] = 7
    # 同一区域旁边有另一辆没有标注的车（编号 99），不应该被算进来
    tag[260:280, 485:500] = 14
    ids[260:280, 485:500] = 99

    label = build_labels([actor], EGO, CAM, K, W, H, tag_img=tag, id_img=ids)[0]
    assert label["visible_px"] == 20 * 30
    assert label["bbox_visible"] == [455.0, 260.0, 485.0, 280.0]
    # 完整框比可见框大：它不受遮挡影响
    ax1, ay1, ax2, ay2 = label["bbox_amodal"]
    assert ax2 - ax1 == pytest.approx(2.0 * 480 / 17.7)
    assert label["truncation"] == 0.0
    assert 0.0 < label["box_fill"] < 1.0


def test_fully_occluded_object_keeps_its_3d_label():
    # 分割图里一个像素都没有：目标被完全挡住。3D 框和完整 2D 框仍然存在，只是可见像素为 0。
    tag = np.zeros((H, W), np.uint8)
    ids = np.zeros((H, W), np.int32)
    label = build_labels([make_actor(7, 20.0, 0.0)], EGO, CAM, K, W, H, tag_img=tag, id_img=ids)[0]
    assert label["visible_px"] == 0
    assert label["bbox_visible"] is None
    assert label["bbox_amodal"] is not None


def test_object_behind_camera_has_3d_but_no_2d():
    label = build_labels([make_actor(7, -15.0, 0.0)], EGO, CAM, K, W, H)[0]
    assert label["bbox_amodal"] is None and label["bbox_clipped"] is None
    assert label["box3d"]["center"][0] == pytest.approx(-15.0)   # LiDAR 仍然可能看到它


def test_distance_filter_and_sorting():
    states = [make_actor(1, 80.0, 0.0), make_actor(2, 10.0, 0.0), make_actor(3, 150.0, 0.0)]
    labels = build_labels(states, EGO, CAM, K, W, H, max_distance_m=100.0)
    assert [d["id"] for d in labels] == [2, 1]   # 150 m 的被滤掉，其余由近到远


def test_lidar_point_count():
    hits = np.array([7, 7, 7, 0, 12, 7], dtype=np.uint32)
    labels = build_labels([make_actor(7, 20.0, 0.0), make_actor(8, 30.0, 0.0)],
                          EGO, CAM, K, W, H, lidar_obj_idx=hits)
    assert {d["id"]: d["lidar_points"] for d in labels} == {7: 4, 8: 0}


def test_pedestrian_box_follows_the_pose():
    base_center = np.zeros(3)
    base_extent = np.array([0.19, 0.19, 0.93])          # CARLA 的固定胶囊
    # 迈步的姿态：前脚在 +0.40 m，后脚在 -0.30 m；手臂横向到 ±0.30 m
    bones = np.array([[0.40, 0.0, -0.9], [-0.30, 0.0, -0.9], [0.0, 0.30, 0.3], [0.0, -0.30, 0.3], [0.0, 0.0, 0.76]])
    center, extent = pedestrian_box_from_points(bones, base_center, base_extent, margin=0.10)
    assert center == pytest.approx([0.05, 0.0, 0.0])    # 前后不对称，中心随之前移
    assert extent == pytest.approx([0.45, 0.40, 0.93])  # x: (0.5+0.4)/2，y: 0.3+0.1，z 沿用原值


def test_pedestrian_box_never_smaller_than_capsule():
    # 立正站好、手臂贴身时，骨骼范围比胶囊还窄，这时保持原来的尺寸
    bones = np.array([[0.02, 0.05, -0.9], [-0.02, -0.05, 0.7]])
    center, extent = pedestrian_box_from_points(bones, np.zeros(3), np.array([0.19, 0.19, 0.93]), margin=0.10)
    assert center == pytest.approx([0.0, 0.0, 0.0])
    assert extent == pytest.approx([0.19, 0.19, 0.93])


def test_velocity_from_motion():
    actor = make_actor(7, 10.0, 0.0)
    positions = apply_motion_velocity([actor], {}, dt=0.05)
    assert np.allclose(actor.velocity, 0.0)             # 第一帧没有上一帧，保持原值
    moved = make_actor(7, 10.075, 0.0)                  # 一步走了 7.5 cm
    apply_motion_velocity([moved], positions, dt=0.05)
    assert moved.velocity == pytest.approx([1.5, 0.0, 0.0])   # 1.5 m/s，正常步行速度


def test_label_completeness_finds_unlabeled_pixels():
    tag = np.zeros((H, W), np.uint8)
    ids = np.zeros((H, W), np.int32)
    tag[0:10, 0:10] = 14; ids[0:10, 0:10] = 7       # 有标注的车：100 px
    tag[0:10, 20:25] = 14; ids[0:10, 20:25] = 1     # 自车车头：50 px
    tag[0:10, 40:43] = 14; ids[0:10, 40:43] = 4242  # 地图里的静态停放车辆：30 px，没有对应的 actor
    labels = build_labels([make_actor(7, 20.0, 0.0)], EGO, CAM, K, W, H, tag_img=tag, id_img=ids)
    assert label_completeness(labels, tag, ids, ego_id=1) == dict(labeled=100, ego=50, unlabeled=30)

    # 再加一辆"存在但超出标注距离"的车（actor 8）：它的像素没有标注，但原因不同，要分开统计
    tag[0:10, 60:62] = 14; ids[0:10, 60:62] = 8     # 20 px
    result = label_completeness(labels, tag, ids, ego_id=1, known_actor_ids=[7, 8])
    assert result["unlabeled"] == 50
    assert result["unlabeled_out_of_range"] == 20   # actor 8：过滤设置导致，不是错误
    assert result["unlabeled_non_actor"] == 30      # 编号 4242：真正的漏标
