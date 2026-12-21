"""Hand-checkable tests for sparsification / AUSE / calibration / ensembles.

    uv run pytest tests/test_uncertainty.py -v
"""

import math

import numpy as np
import pytest

from mp1.uncertainty import (ause, coverage, ensemble_combine, fit_temperature,
                             sparsification_curve)

ERR = np.array([4.0, 3.0, 2.0, 1.0])
F = np.array([0.0, 0.25, 0.5, 0.75])        # remove 0, 1, 2, 3 of the 4 pixels
BACKWARDS = np.array([1.0, 2.0, 3.0, 4.0])  # sigma that ranks the errors backwards


# ---- sparsification ------------------------------------------------------------
def test_curve_perfect_ranking():
    # remove 4, then 3, then 2: remaining means [4,3,2,1]->2.5, [3,2,1]->2, [2,1]->1.5, [1]->1
    assert np.allclose(sparsification_curve(ERR, ERR.copy(), F), [2.5, 2.0, 1.5, 1.0])


def test_curve_worst_ranking():
    # removes the SMALLEST first: [4,3,2,1]->2.5, [4,3,2]->3, [4,3]->3.5, [4]->4
    assert np.allclose(sparsification_curve(ERR, BACKWARDS, F), [2.5, 3.0, 3.5, 4.0])


def test_curve_rmse_mode():
    # sqrt(mean of squares): [16,9,4,1]->sqrt(7.5), [9,4,1]->sqrt(14/3), [4,1]->sqrt(2.5), [1]->1
    want = [math.sqrt(7.5), math.sqrt(14 / 3), math.sqrt(2.5), 1.0]
    assert np.allclose(sparsification_curve(ERR, ERR.copy(), F, mode="rmse"), want)


def test_curve_normalize():
    assert np.allclose(sparsification_curve(ERR, ERR.copy(), F, normalize=True),
                       [1.0, 0.8, 0.6, 0.4])


def test_scaling_sigma_does_not_change_curve():
    # temperature multiplies every sigma by T > 0 -> same ORDER -> same curve -> same AUSE
    sig = np.array([0.3, 0.1, 0.4, 0.2])
    assert np.allclose(sparsification_curve(ERR, sig, F),
                       sparsification_curve(ERR, 2.5 * sig, F))


# ---- AUSE ------------------------------------------------------------------------
def test_ause_perfect_is_zero():
    oracle = sparsification_curve(ERR, ERR.copy(), F)
    assert ause(oracle, oracle, F) == pytest.approx(0.0, abs=1e-12)


def test_ause_worst():
    # difference [0,1,2,3] at x [0,.25,.5,.75]: 0.25 * (0/2 + 1 + 2 + 3/2) = 1.125
    model = sparsification_curve(ERR, BACKWARDS, F)
    oracle = sparsification_curve(ERR, ERR.copy(), F)
    a = ause(model, oracle, F)
    assert a == pytest.approx(1.125)
    assert isinstance(a, float)


# ---- calibration -----------------------------------------------------------------
def test_coverage():
    # residuals [1,-1,2,-2], sigma 1: within 1 sigma -> 2/4; within 2 sigma -> 4/4
    r, s = np.array([1.0, -1.0, 2.0, -2.0]), np.ones(4)
    assert coverage(r, s, 1.0) == pytest.approx(0.5)
    assert coverage(r, s, 2.0) == pytest.approx(1.0)
    assert isinstance(coverage(r, s, 1.0), float)


def test_temperature_overconfident():
    # T^2 = mean(r^2/sigma^2) = (1+1+4+4)/4 = 2.5 -> T = 1.581 > 1; coverage@1 = 0.5 < 0.683
    r, s = np.array([1.0, -1.0, 2.0, -2.0]), np.ones(4)
    assert fit_temperature(r, s) == pytest.approx(math.sqrt(2.5), abs=1e-6)


def test_temperature_underconfident():
    # errors half of sigma: coverage@1 = 1.0 (ABOVE 0.683) -> under-confident -> T = 0.5 < 1
    r, s = np.array([0.5, -0.5]), np.ones(2)
    assert coverage(r, s, 1.0) == pytest.approx(1.0)
    assert fit_temperature(r, s) == pytest.approx(0.5)


def test_temperature_calibrated():
    assert fit_temperature(np.array([0.5, -2.0]), np.array([0.5, 2.0])) == pytest.approx(1.0)


def test_temperature_fixes_size():
    # after sigma' = T * sigma, mean(z^2) = 1 exactly (that's what T is defined to do)
    rng = np.random.default_rng(0)
    r, s = rng.normal(0, 3.0, 10_000), np.ones(10_000)
    t = fit_temperature(r, s)
    assert np.mean((r / (t * s)) ** 2) == pytest.approx(1.0)


# ---- ensembles -------------------------------------------------------------------
def test_ensemble_combine():
    mus = np.array([[1.0, 2.0], [3.0, 2.0]])      # 2 members, 2 pixels
    sigmas = np.array([[1.0, 1.0], [1.0, 3.0]])
    mu, var, ale, epi = ensemble_combine(mus, sigmas)
    assert np.allclose(mu, [2.0, 2.0])
    assert np.allclose(ale, [1.0, 5.0])     # (1+1)/2, (1+9)/2
    assert np.allclose(epi, [1.0, 0.0])     # members disagree on pixel 0 only
    assert np.allclose(var, [2.0, 5.0])


def test_ensemble_matches_pooled_points():
    # brute force: the mixture variance = variance of samples pooled from all members
    rng = np.random.default_rng(0)
    mus, sigmas = np.array([[0.0], [2.0]]), np.array([[1.0], [0.5]])
    pooled = np.concatenate([rng.normal(m, s, 200_000) for m, s in zip(mus[:, 0], sigmas[:, 0])])
    _, var, _, _ = ensemble_combine(mus, sigmas)
    assert var[0] == pytest.approx(pooled.var(), rel=0.01)   # 0.625 + 1 = 1.625
