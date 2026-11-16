"""渲染损坏检测（capture/quality.py）的单元测试：全部用合成图像，不需要服务器。"""
import json
import os

import numpy as np
import pytest

from capture.dataset import SequenceReader, SequenceWriter
from capture.quality import (FRAME_JUMP_THRESHOLD, MAGENTA_SHARE_THRESHOLD, QualityTracker, check_frame,
                             frame_jump, frame_ranges, magenta_share, strict_magenta_share)


def _natural(seed=0, h=100, w=100):
    """随机"自然色"图：以灰色为基调，三个通道只有小幅独立扰动（像道路、建筑、天空），不会出现品红方向。"""
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 220, (h, w, 1))
    noise = rng.integers(-15, 16, (h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)        # BGR


def _inject(img, share, color=(255, 60, 255), seed=1):
    """把恰好 share 比例的像素换成 color（BGR），返回新图。"""
    out = img.copy()
    flat = out.reshape(-1, 3)
    rng = np.random.default_rng(seed)
    idx = rng.choice(flat.shape[0], int(round(share * flat.shape[0])), replace=False)
    flat[idx] = color
    return out


def test_clean_natural_image_is_not_flagged():
    img = _natural()
    r = check_frame(img, _natural(seed=0))
    assert r["magenta_share"] == 0.0                     # 通道间最多差 30 级，够不到 40 的品红门槛
    assert r["frame_jump"] == 0.0 and not r["suspect"] and r["reasons"] == []


def test_injected_share_is_reported_exactly():
    img = _inject(_natural(), 0.05)                       # 10000 个像素里换 500 个
    assert magenta_share(img) == pytest.approx(0.05)
    # (255, 60, 255)：B、R 都 > 180，G < 120，也算严格品红
    assert strict_magenta_share(img) == pytest.approx(0.05)
    r = check_frame(img)
    assert r["suspect"] and r["reasons"] == ["magenta"]
    # 暗一些的粉色：min(R,B) − G = 120 − 70 = 50 ≥ 40，算品红方向；但够不上严格品红
    pink = _inject(_natural(), 0.03, color=(120, 70, 130))
    assert magenta_share(pink) == pytest.approx(0.03) and strict_magenta_share(pink) == 0.0


def test_margin_boundary():
    img = np.zeros((10, 10, 3), np.uint8)
    img[0, 0] = (100, 60, 100)                            # 差 40：恰好够上门槛（≥）
    img[0, 1] = (100, 61, 100)                            # 差 39：不够
    assert magenta_share(img) == pytest.approx(0.01)


def test_threshold_boundary_is_strictly_greater():
    n = 10000
    at = _inject(_natural(), MAGENTA_SHARE_THRESHOLD)     # 恰好 2%：不算超标
    over = _inject(_natural(), MAGENTA_SHARE_THRESHOLD + 1 / n)   # 多一个像素：超标
    assert not check_frame(at)["suspect"]
    assert check_frame(over)["suspect"]


def test_frame_jump():
    a = np.full((4, 4, 3), 100, np.uint8)
    b = np.full((4, 4, 3), 140, np.uint8)
    assert frame_jump(a, None) is None                    # 第一帧没有前一帧
    assert frame_jump(b, a) == 40.0                       # 每个通道都差 40
    assert not check_frame(b, a)["suspect"]               # 恰好等于阈值不算
    c = np.full((4, 4, 3), 141, np.uint8)
    assert check_frame(c, a)["reasons"] == ["frame_jump"]
    assert FRAME_JUMP_THRESHOLD == 40.0


def test_tracker_summary_and_ranges():
    assert frame_ranges([9, 3, 4, 5]) == [[3, 5], [9, 9]]
    t = QualityTracker()
    clean, bad = _natural(), _inject(_natural(), 0.1)
    for i, img in enumerate([clean, clean, bad, bad, clean]):
        t.add(i, check_frame(img))
    s = t.summary()
    assert s["corrupted_frames"] == [2, 3] and s["corrupted_ranges"] == [[2, 3]]
    assert s["max_corruption_share"] == pytest.approx(0.1)


def test_old_meta_without_image_quality_is_readable(tmp_path):
    # 加检测之前采的数据：stats 里没有 image_quality，读取不能出错
    writer = SequenceWriter(str(tmp_path), with_lidar=False)
    writer.write_meta(dict(camera=dict(intrinsics=np.eye(3).tolist()), stats=dict(dynamic_pixels={})))
    img = np.zeros((4, 6, 4), np.uint8)
    writer.write_frame(0, img, img, img, dict(frame=0, scenario_status=None, labels=[]))
    reader = SequenceReader(str(tmp_path))
    assert "image_quality" not in reader.meta["stats"]
    assert reader.meta["stats"].get("image_quality") is None
    assert len(reader) == 1
