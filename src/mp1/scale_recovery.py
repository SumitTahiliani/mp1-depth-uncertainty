"""Metric scale from the robot's known camera height.  >>> HAND-CODED BY SUMIT <<<

Why: the network was trained on NYU (handheld Kinect, ~1-1.5 m high). The TurtleBot 4
camera is 0.24 m high, so its depth comes out ~2.8x too far, but the SHAPE is fine
(oracle-rescaled AbsRel 1.60 -> 0.23 on sim frames). One global factor fixes it,
and the robot can compute that factor itself, with no ground truth:

Geometry (pinhole, LEVEL camera = zero pitch, flat floor):
    a floor point at height -h below the camera that projects to image row v satisfies
        (v - cy) / fy = h / Z      ->      Z_floor(v) = fy * h / (v - cy)      for v > cy
    Rows below the principal point see the floor; the further down, the closer.
    Worked number (sim camera fy = 221.8, cy = 120, h = 0.24):
        v = 200 (80 rows below centre) -> Z = 221.8 * 0.24 / 80 = 0.665 m
        v = 140 (20 rows below)        -> Z = 2.66 m

Scale:  s = median over floor pixels of  Z_floor / Z_pred      ; depth_metric = s * Z_pred
    median, not mean: obstacles standing on the floor (the pole) are outliers -- their
    true depth is SMALLER than the floor behind them, so their ratio is off; the median
    ignores a minority of such pixels.
Failure modes to mention: camera pitch != 0 (use TF to correct), non-flat floor/ramps,
bottom of the image full of obstacles (median breaks if >50% of floor pixels aren't floor),
rows too close to cy (Z blows up; tiny errors in v -> huge Z errors -> skip a margin).
"""

import numpy as np


def floor_depth(K: np.ndarray, cam_height: float, H: int, W: int) -> np.ndarray:
    """Geometric depth of the floor at every pixel, (H, W). NaN where the row is at or
    above the principal point (v <= cy): those rows don't see the floor.
    K: 3x3 intrinsics (fy = K[1,1], cy = K[1,2]); cam_height in metres.

    Steps:
      1. v = row indices 0..H-1 (as a column, shape (H, 1))
      2. dv = v - cy
      3. Z = fy * cam_height / dv where dv > 0, else NaN
      4. broadcast to (H, W)  (every pixel in a row has the same floor depth)
    Checkpoint: fy 221.8, cy 120, h 0.24 -> row 200 = 0.6654 m, row 140 = 2.6616 m, row 100 = NaN
    """
    fy = K[1, 1]
    cy = K[1, 2]
    v = np.arange(H, dtype=np.float64)[:, None]
    dv = v - cy
    mask = dv > 0
    Z = np.full_like(dv, np.nan)    

    Z[mask] = fy * cam_height / dv[mask]

    return np.broadcast_to(Z, (H, W)).copy()
    

def floor_scale(pred: np.ndarray, K: np.ndarray, cam_height: float,
                row_margin: int = 20, max_floor_depth: float = 5.0) -> tuple[float, int]:
    """Global scale s so that s * pred matches the floor geometry. Returns (s, n_pixels).
    pred: (H, W) predicted depth in metres.

    Steps:
      1. Zf = floor_depth(K, cam_height, H, W)
      2. use = rows v > cy + row_margin  (skip near the horizon: Z explodes there)
               AND Zf < max_floor_depth  AND pred finite and > 0
      3. s = median(Zf[use] / pred[use])
      4. return float(s), int(use.sum())
    Checkpoint: if pred = 2.8 * Zf everywhere on the floor -> s = 1/2.8 = 0.357.
    """
    # [Written by Claude at Sumit's request, Dec 21 -- re-type from blank before the gate]
    H, W = pred.shape                                             # attribute, not a method
    cy = K[1, 2]
    Zf = floor_depth(K, cam_height, H, W)
    v = np.arange(H, dtype=np.float64)[:, None]                   # (H, 1), broadcasts over W
    with np.errstate(invalid="ignore"):                           # NaN < 5 -> False, silently
        use = (v > cy + row_margin) & (Zf < max_floor_depth) \
              & np.isfinite(pred) & (pred > 0)
    s = np.median(Zf[use] / pred[use])                            # median: obstacles are outliers
    return float(s), int(use.sum())


def floor_fit(pred: np.ndarray, K: np.ndarray, cam_height: float, row_margin: int = 20,
              max_floor_depth: float = 5.0, k_mad: float = 3.0, n_iter: int = 2
              ) -> tuple[float, float, int]:
    """RANGE-DEPENDENT scale: fit  ln Z_floor = a + b * ln Z_pred  on floor pixels.
    Returns (a, b, n_kept).  Apply as  mu_metric = a + b * mu  (mu = ln Z_pred).
        b = 1  -> plain global scale, s = e^a (same as floor_scale).
        b > 1  -> STRETCH: far predictions pushed further out (undoes depth compression).
    Why log-linear: the network's error looks multiplicative AND grows with range
    (near ok, far squashed), i.e. Z_true ≈ e^a * Z_pred^b, a straight line in log-log.

    Steps:
      1. Same pixel mask as floor_scale (rows v > cy + row_margin, Zf < max, pred valid).
      2. x = ln pred[use],  y = ln Zf[use]
      3. robust line fit, n_iter times:
           b, a = np.polyfit(x[keep], y[keep], 1)          # note the order: slope first
           r = y - (a + b * x)                              # residuals of ALL used pixels
           keep = |r - median(r[keep])| <= k_mad * MAD      # MAD = median |r - median(r[keep])|
         (start with keep = all True; guard MAD = 0 with max(MAD, 1e-9))
         -> pole/box pixels on the floor rows have big residuals and get dropped,
            like the median did for floor_scale.
      4. final polyfit on keep; return float(a), float(b), int(keep.sum())
    Checkpoint: pred built so that ln pred = (ln Zf + 1.0) / 1.3  -> a = -1.0, b = 1.3.
      Hand check: true floor at 1 m -> ln pred = 1/1.3 = 0.769 -> pred = 2.16 m;
                  back: a + b * 0.769 = -1.0 + 1.0 = 0 -> 1 m.
    Failure mode (the big one): the line is fitted on floor depths 0.45-2.7 m only, and
    then EXTRAPOLATED to walls at 5-20 m. If the network compresses walls differently
    from floor, the fit won't transfer. That's what sim_infer's GT check measures.
    """
    # [Written by Claude at Sumit's request, Dec 22 -- re-type from blank before the gate]
    H, W = pred.shape
    cy = K[1, 2]
    Zf = floor_depth(K, cam_height, H, W)                         # the ruler: known floor depth
    v = np.arange(H, dtype=np.float64)[:, None]
    with np.errstate(invalid="ignore"):
        use = (v > cy + row_margin) & (Zf < max_floor_depth) \
              & np.isfinite(pred) & (pred > 0)
    x = np.log(pred[use])                                          # what the network said (log m)
    y = np.log(Zf[use])                                            # what the floor says   (log m)

    keep = np.ones_like(x, dtype=bool)
    for _ in range(n_iter):
        b, a = np.polyfit(x[keep], y[keep], 1)                     # straight line y = a + b x
        r = y - (a + b * x)                                        # how far each pixel is off the line
        med = np.median(r[keep])
        mad = np.median(np.abs(r[keep] - med))                     # robust "typical spread"
        keep = np.abs(r - med) <= k_mad * max(mad, 1e-9)           # drop the pole / boxes
    b, a = np.polyfit(x[keep], y[keep], 1)
    return float(a), float(b), int(keep.sum())
