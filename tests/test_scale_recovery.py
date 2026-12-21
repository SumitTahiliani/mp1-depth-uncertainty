"""Hand-checkable tests for floor-based metric scale recovery.

    uv run pytest tests/test_scale_recovery.py -v
"""

import numpy as np
import pytest

from mp1.scale_recovery import floor_depth, floor_scale

# the TB4 sim camera at native 320x240
K = np.array([[221.8, 0.0, 160.0], [0.0, 221.8, 120.0], [0.0, 0.0, 1.0]])
H, W, CAM_H = 240, 320, 0.24


def test_floor_depth_values():
    Z = floor_depth(K, CAM_H, H, W)
    assert Z.shape == (H, W)
    assert Z[200, 0] == pytest.approx(221.8 * 0.24 / 80)     # 0.6654 m
    assert Z[140, 77] == pytest.approx(221.8 * 0.24 / 20)    # 2.6616 m
    assert np.isnan(Z[100, 5]) and np.isnan(Z[120, 5])       # at/above the horizon: no floor


def test_floor_depth_same_along_a_row():
    Z = floor_depth(K, CAM_H, H, W)
    assert np.allclose(Z[180], Z[180, 0])


def test_scale_exact():
    # a network that reads the floor 2.8x too far -> s = 1/2.8
    pred = 2.8 * np.nan_to_num(floor_depth(K, CAM_H, H, W), nan=20.0)
    s, n = floor_scale(pred, K, CAM_H)
    assert s == pytest.approx(1 / 2.8)
    assert n > 0 and isinstance(s, float) and isinstance(n, int)


def test_scale_ignores_an_obstacle():
    # a pole covering 10% of the floor columns, predicted at 1 m (not floor depth):
    # the median must still give 1/2.8
    pred = 2.8 * np.nan_to_num(floor_depth(K, CAM_H, H, W), nan=20.0)
    pred[:, 150:182] = 1.0
    s, _ = floor_scale(pred, K, CAM_H)
    assert s == pytest.approx(1 / 2.8, rel=1e-6)


def test_margin_and_range_respected():
    # rows within 20 of cy, or floor beyond 5 m, must not be used:
    # corrupt them and the answer must not change
    pred = 2.8 * np.nan_to_num(floor_depth(K, CAM_H, H, W), nan=20.0)
    pred[121:141, :] = 999.0                 # near the horizon (inside the margin)
    s, n = floor_scale(pred, K, CAM_H)
    assert s == pytest.approx(1 / 2.8)
    # rows used: v > 140 and Zf < 5 m (Zf < 5 holds for v > 130.6, so the margin binds)
    assert n == (H - 141) * W
