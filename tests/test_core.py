import numpy as np
import pytest

from epi.evaluate import ap_101, evaluate_predictions, iou_matrix


def test_iou_identical_and_disjoint():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 0.0]])


def test_iou_half_overlap():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[5, 0, 15, 10]], float)
    assert np.isclose(iou_matrix(a, b)[0, 0], 50 / 150)


def test_ap_perfect_ranking():
    # 0.995, not 1.0: the last of the 101 points falls on the closing (1, 0) point, as in ultralytics.
    assert np.isclose(ap_101(np.array([0.5, 1.0]), np.array([1.0, 1.0])), 0.995)


def test_perfect_predictions():
    gt = {
        "a.jpg": {
            "cls": np.array([0, 2]),
            "box": np.array([[0, 0, 10, 10], [20, 20, 40, 40]], float),
            "side": np.array([10.0, 20.0]),
        },
        "b.jpg": {
            "cls": np.array([1, 3]),
            "box": np.array([[5, 5, 25, 25], [50, 50, 90, 90]], float),
            "side": np.array([20.0, 40.0]),
        },
    }
    preds = {k: {"box": v["box"], "cls": v["cls"], "conf": np.full(len(v["cls"]), 0.9)} for k, v in gt.items()}
    _, summary = evaluate_predictions(preds, gt)
    assert np.isclose(summary["mAP50"], 0.995)
    assert summary["false_alarms"] == 0


def test_tiles_cover_the_image():
    pytest.importorskip("torch")
    from epi.inference import make_tiles

    tiles = make_tiles(2048, 1360, 3)
    assert len(tiles) == 9
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 2048
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1360
