"""几何模块的单元测试。

每个测试都选一个"手算就能知道答案"的情形，这样测试本身也是对公式的说明。
运行：pytest -q
"""
import math

import numpy as np
import pytest

from capture import geometry as geo

W, H, FOV = 960, 540, 90.0
K = geo.intrinsics(W, H, FOV)
IDENTITY = np.eye(4)  # 相机放在世界原点、朝向 +x


def test_intrinsics_fov_90():
    # 视场角 90° 时 tan(45°) = 1，所以焦距 = 半个图像宽度
    assert K[0, 0] == pytest.approx(480.0)
    assert K[1, 1] == pytest.approx(480.0)
    assert (K[0, 2], K[1, 2]) == (480.0, 270.0)


def test_transform_matrix_matches_carla():
    """自己写的矩阵必须和 CARLA 的 get_matrix() 逐元素一致。构造 Transform 不需要启动服务器。"""
    carla = pytest.importorskip("carla")
    rng = np.random.default_rng(0)
    for _ in range(200):
        loc = rng.uniform(-100, 100, 3)
        roll, pitch, yaw = rng.uniform(-180, 180), rng.uniform(-89, 89), rng.uniform(-180, 180)
        tf = carla.Transform(carla.Location(*map(float, loc)),
                             carla.Rotation(roll=float(roll), pitch=float(pitch), yaw=float(yaw)))
        ours = geo.transform_matrix(loc, (roll, pitch, yaw))
        np.testing.assert_allclose(ours, np.array(tf.get_matrix()), atol=1e-4)


def test_invert_rigid_is_true_inverse():
    m = geo.transform_matrix((3.0, -2.0, 1.5), (10.0, -5.0, 120.0))
    np.testing.assert_allclose(geo.invert_rigid(m) @ m, np.eye(4), atol=1e-12)


def test_yaw_roundtrip():
    m = geo.transform_matrix((0, 0, 0), (0.0, 0.0, 37.0))
    assert math.degrees(geo.yaw_from_matrix(m)) == pytest.approx(37.0)


def test_point_straight_ahead_hits_image_center():
    # 正前方 10 米的点应该落在主点上，深度是 10
    p_cv = geo.world_to_camera_cv(np.array([[10.0, 0.0, 0.0]]), IDENTITY)
    np.testing.assert_allclose(p_cv, [[0.0, 0.0, 10.0]])
    np.testing.assert_allclose(geo.project(K, p_cv), [[480.0, 270.0]])


def test_point_right_and_up():
    # CARLA 坐标：y 朝右、z 朝上。前方 10 m、右 2 m、上 1 m 的点：
    #   u = 480 + 480 * 2/10 = 576（图像右侧）
    #   v = 270 - 480 * 1/10 = 222（图像上方，v 变小）
    p_cv = geo.world_to_camera_cv(np.array([[10.0, 2.0, 1.0]]), IDENTITY)
    np.testing.assert_allclose(geo.project(K, p_cv), [[576.0, 222.0]])


def test_camera_pose_is_respected():
    # 相机向前移 5 m 后，世界里 x = 15 的点离相机 10 m
    cam = geo.transform_matrix((5.0, 0.0, 0.0), (0, 0, 0))
    p_cv = geo.world_to_camera_cv(np.array([[15.0, 0.0, 0.0]]), cam)
    assert p_cv[0, 2] == pytest.approx(10.0)
    # 相机右转 90°（yaw = +90° 在 CARLA 里是朝 +y）后，世界里 +y 方向的点在正前方
    cam = geo.transform_matrix((0, 0, 0), (0, 0, 90.0))
    p_cv = geo.world_to_camera_cv(np.array([[0.0, 8.0, 0.0]]), cam)
    np.testing.assert_allclose(p_cv, [[0.0, 0.0, 8.0]], atol=1e-9)


def test_box_corners_shape_and_size():
    c = geo.box_corners((2.3, 1.0, 0.75))
    assert c.shape == (8, 3)
    np.testing.assert_allclose(c.max(axis=0) - c.min(axis=0), [4.6, 2.0, 1.5])  # 全尺寸 = 2 × extent


def test_amodal_bbox_of_car_ahead():
    # 一辆 4.6 × 2.0 × 1.5 m 的车，中心在正前方 20 m，与相机同高、同向。
    # 离相机最近的面在 x = 17.7 m，它决定了框的大小：
    #   宽 = 2.0 m * 480 / 17.7 = 54.24 px，高 = 1.5 m * 480 / 17.7 = 40.68 px
    corners_world = geo.box_corners((2.3, 1.0, 0.75)) + np.array([20.0, 0.0, 0.0])
    corners_cv = geo.world_to_camera_cv(corners_world, IDENTITY)
    x1, y1, x2, y2 = geo.amodal_bbox(corners_cv, K)
    assert x2 - x1 == pytest.approx(2.0 * 480 / 17.7, abs=1e-6)
    assert y2 - y1 == pytest.approx(1.5 * 480 / 17.7, abs=1e-6)
    assert (x1 + x2) / 2 == pytest.approx(480.0)
    assert (y1 + y2) / 2 == pytest.approx(270.0)


def test_farther_object_is_smaller():
    def width_at(distance):
        corners = geo.box_corners((2.3, 1.0, 0.75)) + np.array([distance, 0.0, 0.0])
        x1, _, x2, _ = geo.amodal_bbox(geo.world_to_camera_cv(corners, IDENTITY), K)
        return x2 - x1
    assert width_at(40.0) < width_at(20.0) < width_at(10.0)


def test_box_behind_camera_has_no_bbox():
    corners = geo.box_corners((2.3, 1.0, 0.75)) + np.array([-20.0, 0.0, 0.0])
    assert geo.amodal_bbox(geo.world_to_camera_cv(corners, IDENTITY), K) is None


def test_box_straddling_camera_plane_is_clipped_not_flipped():
    # 车在自车右侧并排：包围盒一半在相机前、一半在相机后。
    # 不做近平面裁剪的话，后方的角点会被投影到图像左侧，框会横跨整幅图。
    corners = geo.box_corners((2.3, 1.0, 0.75)) + np.array([0.5, 3.0, 0.0])
    bbox = geo.amodal_bbox(geo.world_to_camera_cv(corners, IDENTITY), K)
    assert bbox is not None
    assert all(math.isfinite(v) for v in bbox)
    assert bbox[0] > 480.0  # 整个框都在图像右半边


def test_clip_segment_to_near():
    near = 0.1
    front, back = np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -5.0])
    assert geo.clip_segment_to_near(back, back, near) is None
    p, q = geo.clip_segment_to_near(back, front, near)
    assert p[2] == pytest.approx(near) and q[2] == pytest.approx(5.0)


def test_truncation():
    assert geo.truncation((100, 100, 200, 200), W, H) == 0.0            # 完全在图内
    assert geo.truncation((-50, 100, 50, 200), W, H) == pytest.approx(0.5)  # 一半在左边界外
    assert geo.truncation((-200, 100, -100, 200), W, H) == 1.0          # 完全在图外


def test_left_handed_to_right_handed():
    # CARLA 里"右前方"的点，在右手系里 y 为负
    np.testing.assert_allclose(geo.ue_to_rh_points(np.array([[5.0, 2.0, 1.0]])), [[5.0, -2.0, 1.0]])
    # CARLA 里 yaw = +30° 是向右转；右手系里向右转是负角
    assert geo.ue_to_rh_yaw(math.radians(30.0)) == pytest.approx(math.radians(-30.0))
    # 超出一圈的角度会被归一化回 [-π, π]
    assert geo.ue_to_rh_yaw(math.radians(-400.0)) == pytest.approx(math.radians(40.0))
    assert abs(geo.ue_to_rh_yaw(math.radians(180.0))) == pytest.approx(math.pi)
