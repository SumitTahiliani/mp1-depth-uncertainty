"""Hand-checkable tests for the uncertainty-aware costmap rule.

    uv run pytest tests/test_costmap_rule.py -v
"""

import numpy as np
import pytest

from mp1.costmap_rule import RuleConfig, backproject, pixel_heights, split_clouds
from mp1.scale_recovery import floor_depth

K = np.array([[221.8, 0.0, 160.0], [0.0, 221.8, 120.0], [0.0, 0.0, 1.0]])
H, W, CAM_H = 240, 320, 0.24


def floor_scene():
    """Perfect floor below the horizon, 20 m wall above it."""
    return np.nan_to_num(floor_depth(K, CAM_H, H, W), nan=20.0)


def test_backproject_centre_and_offset():
    z = np.full((H, W), 2.0)
    m = np.zeros((H, W), bool)
    m[120, 160] = True                       # principal point -> straight ahead
    m[120, 160 + 111] = True                 # 111 px right -> X = 111 * 2 / 221.8 = 1.0009 m
    p = backproject(z, K, m)
    assert p[0] == pytest.approx([0.0, 0.0, 2.0])
    assert p[1][0] == pytest.approx(111 * 2.0 / 221.8)


def test_floor_has_zero_height():
    h = pixel_heights(floor_scene(), K, CAM_H)
    assert np.allclose(h[121:], 0.0, atol=1e-9)


def test_perfect_floor_never_marks():
    z = floor_scene()
    mark, clear = split_clouds(z, z, np.full((H, W), 0.1), K, CAM_H)
    assert len(mark) == 0 and len(clear) > 0          # floor clears, never marks


def test_far_phantom_is_vetoed():
    z_near = floor_scene()
    z_near[60:120, :] = 1.2                  # wall squashed to 1.2 m by the global scale
    z_far = z_near.copy()
    z_far[60:120, :] = 15.0                  # the 2-dial fit says it's really far
    mark, _ = split_clouds(z_near, z_far, np.full((H, W), 0.1), K, CAM_H)
    assert len(mark) == 0
    mark2, _ = split_clouds(z_near, z_near, np.full((H, W), 0.1), K, CAM_H)
    assert len(mark2) > 0                    # without the veto it WOULD mark


def test_near_edge_and_uncertain_never_clears():
    z = floor_scene()
    z[100:121, 150:170] = 0.89               # a pole read at 0.89 m (true 0.64)
    sig = np.full((H, W), 0.1)
    sig[100:121, 150:170] = 0.5              # uncertain pole
    mark, clear = split_clouds(z, z, sig, K, CAM_H, RuleConfig(k=1.0))
    assert np.allclose(mark[:, 2], 0.89 * np.exp(-0.5))   # placed at 0.54 m, the near edge
    assert not np.any(np.isclose(clear[:, 2], 0.89))      # high-sigma pole pixels don't clear
