"""scripts/07_legacy_crosscheck.py 的测试：导出成 eval_2d.py 的布局，原样运行 legacy/2d/eval_2d.py。

核心是一个手算例子：同一份配对结果，eval_2d 的全点插值与 COCO 的 101 点插值给出不同的 AP，
差值正好是插值约定的差别——这就是 07_legacy_crosscheck.py 在真实数据上看到 legacy 与 ours 不同的原因。
eval_2d.py 是 Yue Chen 的原始代码，这里只用 subprocess（sys.executable）调用，不 import、不修改。
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

GT_A, GT_B = [0.0, 0.0, 10.0, 10.0], [20.0, 0.0, 30.0, 10.0]
FAR = [100.0, 100.0, 110.0, 110.0]   # 不与任何真值重叠


def _load_script():
    path = ROOT / "scripts" / "07_legacy_crosscheck.py"
    spec = importlib.util.spec_from_file_location("legacy_crosscheck", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _three_frames():
    """3 帧、2 个真值、3 个检测：0.9 命中 A（TP）、0.8 打空（FP）、0.7 命中 B（TP）。

    FP 故意放在没有真值的第 1 帧：eval_2d 只评估 gt 和 det 都有文件的帧，导出时若漏写这一帧的空真值文件，
    这个 FP 会被整帧丢掉，AP 变成 1——测试也就顺带检查了"空帧也要写"。
    """
    empty = np.zeros((0, 4))
    return [
        (np.array([GT_A]), np.array([GT_A]), np.array([0.9])),
        (empty, np.array([FAR]), np.array([0.8])),
        (np.array([GT_B]), np.array([GT_B]), np.array([0.7])),
    ]


def test_xyxy_to_legacy_anns():
    xc = _load_script()
    # [x1, y1, x2, y2] = [10, 20, 40, 60] → [x, y, w, h] = [10, 20, 30, 40]（连续像素坐标，不加 1）
    gt = xc.xyxy_to_legacy_anns(np.array([[10, 20, 40, 60]]))
    assert gt == [{"category_id": 0, "bbox": [10.0, 20.0, 30.0, 40.0]}]   # vehicle 在 eval_2d 里是 0；真值不带 score
    det = xc.xyxy_to_legacy_anns(np.array([[10, 20, 40, 60]]), np.array([0.5]))
    assert det[0]["score"] == 0.5


def test_legacy_all_point_differs_from_coco_101(tmp_path):
    xc = _load_script()
    frames = _three_frames()
    gt_root, det_root = xc.export_legacy_layout(str(tmp_path / "export"), frames)
    # 没有真值的第 1 帧也写了一个空列表
    with open(Path(gt_root) / "frames" / "000001" / "gt_2d_coco.json") as f:
        assert json.load(f) == {"annotations": []}

    legacy = xc.legacy_vehicle_stats(xc.run_legacy(gt_root, det_root, str(tmp_path / "legacy_out")))
    np.testing.assert_allclose(legacy["iou"], np.linspace(0.5, 0.95, 10))
    # 所有检测都与真值完全重合，所以 10 个阈值的配对都一样：TP 2、FP 1
    assert list(legacy["TP"]) == [2] * 10 and list(legacy["FP"]) == [1] * 10

    # 按分数降序累计：
    #   0.9 TP：precision 1,   recall 1/2
    #   0.8 FP：precision 1/2, recall 1/2
    #   0.7 TP：precision 2/3, recall 1
    # eval_2d 的全点插值：两端补点 mrec = [0, 1/2, 1/2, 1, 1]，mpre = [0, 1, 1/2, 2/3, 0]；
    #   从右往左取包络 mpre = [1, 1, 2/3, 2/3, 0]；
    #   recall 变化处 i = 0（0 → 1/2）和 i = 2（1/2 → 1），累加 Δrecall × mpre[i+1]：
    #   AP = (1/2 − 0)·1 + (1 − 1/2)·(2/3) = 1/2 + 1/3 = 5/6 ≈ 0.83333
    # （eval_2d 在 float32 里算，2/3 存成 0.6666667，所以只比到 1e-6）
    all_point = 1 / 2 + 1 / 3
    assert legacy["AP"][0] == pytest.approx(all_point, abs=1e-6)

    # COCO 的 101 点插值（我们与 pycocotools）：r = 0…0.50 共 51 点取 1，r = 0.51…1 共 50 点取 2/3
    #   AP = (51·1 + 50·(2/3)) / 101 ≈ 0.83498
    coco_101 = (51 + 50 * 2 / 3) / 101
    ours = xc.ours_stats(frames)
    assert ours["AP_per_iou"][0] == pytest.approx(coco_101)
    # 同一份配对，用全点插值重算就和 eval_2d 一致：差别只来自插值约定
    assert ours["allpt"][0] == pytest.approx(all_point)
    assert abs(legacy["AP"][0] - coco_101) > 1e-3          # 实际差 0.00165
    # 差值不超过上界 (p(0) − p(1))/100 = (1 − 2/3)/100 ≈ 0.00333
    assert ours["bound"][0] == pytest.approx((1 - 2 / 3) / 100)
    assert abs(legacy["AP"][0] - coco_101) <= ours["bound"][0]

    pytest.importorskip("pycocotools")
    assert xc.pycocotools_ap(frames)[0] == pytest.approx(coco_101, abs=1e-12)


def test_export_refuses_stale_frames(tmp_path):
    # 上次导出了 3 帧、这次只有 2 帧：残留的第 2 帧会被 eval_2d 当成真实数据，所以直接报错而不是悄悄混进去
    xc = _load_script()
    root = str(tmp_path / "export")
    xc.export_legacy_layout(root, _three_frames())
    with pytest.raises(SystemExit):
        xc.export_legacy_layout(root, _three_frames()[:2])
