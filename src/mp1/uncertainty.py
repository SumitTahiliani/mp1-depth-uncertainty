"""Uncertainty evaluation.  >>> HAND-CODED BY SUMIT <<<

All functions take FLAT 1-D numpy arrays over the evaluated pixels (the harness
gathers them across images first). Typical inputs:
    errors      per-pixel error, e.g. |pred - gt| / gt  (AbsRel per pixel)
    uncertainty per-pixel predicted uncertainty, e.g. sigma = exp(s / 2)
                (for an ensemble: total std, see the ensemble notes)

Sparsification (Ilg et al. 2018; Poggi et al. 2020):
    Remove the most-uncertain pixels first and watch the error of what's left.
    Good uncertainty -> the error drops fast as you remove pixels.
    Oracle = the same curve when you remove the truly worst pixels first
    (sort by the error itself): the best any uncertainty could do.
    AUSE = area between the two curves (0 = perfect ranking). We use the RAW
    metric (no normalisation by the first value); say so in the README.

Calibration:
    If sigma is right, a fraction 0.683 of pixels should satisfy |y - mu| <= 1 sigma,
    and 0.954 should satisfy <= 2 sigma (Gaussian). Observed vs expected = calibration.
    Temperature scaling: sigma' = T * sigma, with ONE scalar T fitted on VAL. For a
    Gaussian the NLL-optimal T has a closed form: T^2 = mean( r^2 / sigma^2 ).
    T > 1 -> the model was over-confident; T < 1 -> under-confident.
"""

import numpy as np

FRACTIONS = np.linspace(0.0, 0.99, 100)   # remove 0%, 1%, ..., 99% of pixels


def sparsification_curve(errors: np.ndarray, ranking: np.ndarray,
                         fractions: np.ndarray = FRACTIONS) -> np.ndarray:
    """Mean error of the pixels that REMAIN after removing the top `f` fraction,
    ranked by `ranking` (highest first), for each f in `fractions`.

    errors, ranking: (N,). Returns (len(fractions),).
    Steps:
      1. order = indices sorting `ranking` in DESCENDING order (most uncertain first)
      2. sort the errors by that order
      3. for each f: drop the first int(f * N) sorted errors, take the mean of the rest
    Hint: a cumulative sum over the errors sorted in ASCENDING-ranking order lets you
    get every "mean of the remaining" without a Python loop over pixels (a loop over
    the 100 fractions is fine).
    """
    # TODO
    raise NotImplementedError


def ause(errors: np.ndarray, uncertainty: np.ndarray,
         fractions: np.ndarray = FRACTIONS) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (curve, oracle, ause).
      curve  = sparsification_curve(errors, uncertainty)
      oracle = sparsification_curve(errors, errors)        # rank by the true error
      ause   = area under (curve - oracle) over `fractions` (trapezoid rule: np.trapezoid)
    """
    # TODO
    raise NotImplementedError


def coverage(residual: np.ndarray, sigma: np.ndarray, k: float) -> float:
    """Observed fraction of pixels with |residual| <= k * sigma.
    residual = y - mu in log-depth; sigma = exp(s / 2). Returns a Python float."""
    # TODO
    raise NotImplementedError


def fit_temperature(residual: np.ndarray, sigma: np.ndarray) -> float:
    """Closed-form NLL-optimal T for sigma' = T * sigma:  T = sqrt( mean(r^2 / sigma^2) ).
    Fit on VAL only; apply the same T on test. Returns a Python float."""
    # TODO
    raise NotImplementedError
