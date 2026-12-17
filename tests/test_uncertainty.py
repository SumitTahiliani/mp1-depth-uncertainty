"""Hand-checkable tests for sparsification / AUSE / calibration.

    uv run pytest tests/test_uncertainty.py -v
"""

import math

import numpy as np
import pytest

from mp1.uncertainty import ause, coverage, fit_temperature, sparsification_curve

ERR = np.array([4.0, 3.0, 2.0, 1.0])
F = np.array([0.0, 0.25, 0.5, 0.75])      # remove 0, 1, 2, 3 of the 4 pixels


def test_curve_perfect_ranking():
    # uncertainty ranks exactly like the error: remove 4, then 3, then 2
    # remaining means: [4,3,2,1]->2.5, [3,2,1]->2, [2,1]->1.5, [1]->1
    curve = sparsification_curve(ERR, ERR.copy(), F)
    assert np.allclose(curve, [2.5, 2.0, 1.5, 1.0])


def test_curve_worst_ranking():
    # uncertainty is backwards: removes the SMALLEST errors first
    # remaining: [4,3,2,1]->2.5, [4,3,2]->3, [4,3]->3.5, [4]->4
    curve = sparsification_curve(ERR, np.array([1.0, 2.0, 3.0, 4.0]), F)
    assert np.allclose(curve, [2.5, 3.0, 3.5, 4.0])


def test_ause_perfect_is_zero():
    _, _, a = ause(ERR, ERR.copy(), F)
    assert a == pytest.approx(0.0, abs=1e-9)


def test_ause_worst():
    # curve - oracle = [0, 1, 2, 3] at x = [0, .25, .5, .75]
    # trapezoid: 0.25 * (0/2 + 1 + 2 + 3/2) = 1.125
    curve, oracle, a = ause(ERR, np.array([1.0, 2.0, 3.0, 4.0]), F)
    assert np.allclose(oracle, [2.5, 2.0, 1.5, 1.0])
    assert a == pytest.approx(1.125)


def test_coverage():
    # residuals [1,-1,2,-2], sigma 1: within 1 sigma -> 2/4; within 2 sigma -> 4/4
    r, s = np.array([1.0, -1.0, 2.0, -2.0]), np.ones(4)
    assert coverage(r, s, 1.0) == pytest.approx(0.5)
    assert coverage(r, s, 2.0) == pytest.approx(1.0)
    assert isinstance(coverage(r, s, 1.0), float)


def test_temperature():
    # T^2 = mean(r^2 / sigma^2) = (1 + 1 + 4 + 4) / 4 = 2.5 -> T = 1.5811  (over-confident)
    r, s = np.array([1.0, -1.0, 2.0, -2.0]), np.ones(4)
    assert fit_temperature(r, s) == pytest.approx(math.sqrt(2.5), abs=1e-6)
    # already calibrated: r = sigma everywhere -> T = 1
    assert fit_temperature(np.array([0.5, -2.0]), np.array([0.5, 2.0])) == pytest.approx(1.0)
