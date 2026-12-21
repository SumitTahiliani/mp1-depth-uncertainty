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
