"""Uncertainty evaluation.  >>> HAND-CODED BY SUMIT <<<

All functions take FLAT 1-D numpy arrays over evaluated pixels (the harness pools
pixels across images first -> these are POOLED metrics; say so in the README).
Inputs, as saved by `python -m mp1.ensemble --dump` (.npz):
    r       = ln(d_true) - mu            residual in log-depth (≈ fractional error)
    sigma   = sqrt(sig_ale**2 + sig_epi**2)   predicted std in log-depth
    err     = per-pixel AbsRel = |exp(-r) - 1|   (pred/gt = exp(mu - ln gt) = exp(-r))

Sparsification (Ilg 2018; Poggi 2020): drop the most-uncertain pixels first and
watch the error of what's left. Oracle = drop the truly-worst pixels first (rank
by the error itself) = the best any uncertainty could do. AUSE = area between.
Calibration: coverage at ±kσ should be 0.683 (k=1), 0.954 (k=2) for a Gaussian.
Temperature: sigma' = T * sigma, T fitted on VAL only, applied to test.
"""

import numpy as np

FRACTIONS = np.linspace(0.0, 0.99, 100)   # remove 0%, 1%, ..., 99% of pixels


def sparsification_curve(err: np.ndarray, sigma: np.ndarray,
                         fracs: np.ndarray = FRACTIONS, mode: str = "mean",
                         normalize: bool = False) -> np.ndarray:
    """Error of the pixels that REMAIN after removing the first floor(f*N) pixels,
    ranked by `sigma` (largest first), for each f in `fracs`.

    err, sigma: (N,). Returns (len(fracs),).
    mode="mean": mean(err) of the remaining   (use err = per-pixel AbsRel)
    mode="rmse": sqrt(mean(err**2)) of the remaining (use err = |pred - gt| in m)
    normalize=True: divide the whole curve by curve[0] (so it starts at 1).
    Oracle curve = sparsification_curve(err, err, ...)  -- rank by the error itself.

    Steps:
      1. order = indices that sort sigma DESCENDING (most uncertain first)
      2. e = err[order]  (square it first if mode == "rmse")
      3. for each f: k = int(np.floor(f * N)); value = mean of e[k:]
      4. rmse mode: sqrt at the end; normalize: divide by the first value
    Checkpoint: err [4,3,2,1], sigma = err, fracs [0,.25,.5,.75] -> [2.5, 2, 1.5, 1]
    Hint (speed, 1.2M px): a loop over the 100 fracs is fine; np.mean(e[k:]) each
    time is ~0.2 s total. A reversed cumsum is faster but optional.
    """
    order = np.flip(np.argsort(sigma))
    e = err[order]

    N = len(e)
    curve = []

    if mode == "rmse":
        e = e**2
    for f in fracs: 
        k = int(np.floor(f * N))
        curve.append(e[k:].mean())
    if mode == "rmse":
        curve = np.sqrt(curve)
    curve = np.array(curve)
    if normalize:
        curve = curve / curve[0]
    return curve

def ause(model_curve: np.ndarray, oracle_curve: np.ndarray,
         fracs: np.ndarray = FRACTIONS) -> float:
    """Area between the model's sparsification curve and the oracle's, over `fracs`.
    Trapezoid rule on (model_curve - oracle_curve): np.trapezoid(y, x).
    0 = perfect ranking. Returns a Python float.
    Checkpoint: curves [2.5,3,3.5,4] vs [2.5,2,1.5,1] at [0,.25,.5,.75] -> 1.125"""
    diff = model_curve - oracle_curve

    area = float(np.trapezoid(diff, fracs))

    return area
    

def coverage(r: np.ndarray, sigma: np.ndarray, k: float) -> float:
    """Observed fraction of pixels with |r| <= k * sigma. Returns a Python float.
    Read it: coverage ABOVE 0.683 at k=1 -> sigma too big -> UNDER-confident -> T < 1.
             coverage BELOW 0.683        -> sigma too small -> OVER-confident -> T > 1."""
    cover = np.abs(r) <= k * sigma
    output = float(np.mean(cover))

    return output


def fit_temperature(r: np.ndarray, sigma: np.ndarray) -> float:
    """NLL-optimal scale for sigma' = T * sigma:  T = sqrt(mean((r / sigma)**2)).
    Compute in float64 (1.2M squared ratios in float32 lose precision).
    Fit on VAL only. Returns a Python float.
    Pooled over pixels (not per image) -- one T for the whole model."""
    (np.asarray(r, dtype=np.float64))
    (np.asarray(sigma, dtype=np.float64))

    temperature = np.sqrt((np.mean((r/sigma)**2)))

    return float(temperature)


def ensemble_combine(mus: np.ndarray, sigmas: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mixture of M Gaussians -> one Gaussian per pixel (law of total variance).
    mus, sigmas: (M, N)  -- member m's mean and std at each of N pixels.
    Returns (mu_star, var_star, var_ale, var_epi), each (N,):
        mu_star = mean over members of mu_m
        var_ale = mean over members of sigma_m**2           (aleatoric)
        var_epi = mean over members of (mu_m - mu_star)**2  (epistemic; divide by M)
        var_star = var_ale + var_epi
    Checkpoint: mus [[1,2],[3,2]], sigmas [[1,1],[1,3]]
                -> mu* [2,2], ale [1,5], epi [1,0], total [2,5]
    (mp1/ensemble.py does the same in torch; your version is the checked reference.)"""
    # [Written by Claude at Sumit's request, Dec 21 -- re-type from blank before the gate]
    mus = np.asarray(mus, dtype=np.float64)          # (M, N)
    sigmas = np.asarray(sigmas, dtype=np.float64)    # (M, N)
    mu_star = mus.mean(axis=0)                       # (N,)  average prediction
    var_ale = (sigmas ** 2).mean(axis=0)             # (N,)  avg noise each member expects
    var_epi = ((mus - mu_star) ** 2).mean(axis=0)    # (N,)  member disagreement; /M not /(M-1)
    var_star = var_ale + var_epi                     # law of total variance
    return mu_star, var_star, var_ale, var_epi
