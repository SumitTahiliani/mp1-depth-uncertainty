"""Uncertainty-aware depth -> costmap rule (DECISIONS #18).

[Written by Claude at Sumit's request, Dec 22 -- this is a HAND-CODED item: re-type from
 blank before the gate.]

Inputs per pixel (all at the camera's native H x W):
  z_near  depth from the 1-dial floor scale (accurate up close)              metres
  z_far   depth from the 2-dial floor fit  (right about what is FAR)         metres
  sigma   uncertainty in log units (after T)
Output: two point clouds in the camera OPTICAL frame (x right, y down, z forward):
  MARK   pixels that look like an obstacle AND are really near, placed at the near edge
         z_near * exp(-k sigma). Nav2 source with marking only (never clears).
  CLEAR  confident pixels (sigma < sigma_clear) at z_near, floor included. Nav2 source with
         clearing only, so an unsure pixel can never erase a real obstacle.
Why each step (evidence in DECISIONS #16):
  height band    floor predicted >21% too close floats above 5 cm; 10 cm needs >42%
  veto z_far     the global scale squashes far walls to ~1.5 m (13-34% far phantoms);
                 the 2-dial fit puts them back far (0-2%)
  near edge      the 0.64 m pole reads 0.89 m (too far = unsafe); x e^-sigma -> ~0.71 m
  cap 1.5 m      the 1-dial depth is only accurate to ~1 m; 5 s look-ahead at 0.3 m/s
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class RuleConfig:
    min_h: float = 0.10          # m above floor: below this is floor
    max_h: float = 0.50          # m: above this can't hit a TB4 (~0.35 m tall)
    cap: float = 1.5             # m: max z_near that may mark / clear
    veto: float = 2.0            # m: if z_far says further than this, it's a phantom
    k: float = 1.0               # near-edge margin in sigmas
    sigma_clear: float = 0.37    # log units (~p90 on sim frames): only below this may clear
    stride: int = 1              # keep every n-th pixel per axis (node uses 4: CPU, see below)


def subsample(mask: np.ndarray, stride: int) -> np.ndarray:
    """Keep every stride-th row/column. At 1.5 m one pixel covers 1.5/221.8 = 7 mm, so stride 4
    (2.7 cm) is still finer than the 5 cm costmap voxels: no information lost, 16x fewer points."""
    if stride <= 1:
        return mask
    keep = np.zeros_like(mask)
    keep[::stride, ::stride] = True
    return mask & keep


def pixel_heights(z: np.ndarray, K: np.ndarray, cam_h: float) -> np.ndarray:
    """Height above the floor of each pixel's 3D point (level camera).
    The point is Y = z (v - cy) / fy below the camera, so height = cam_h - Y."""
    H, _ = z.shape
    v = np.arange(H, dtype=np.float64)[:, None]
    return cam_h - z * (v - K[1, 2]) / K[1, 1]


def backproject(z: np.ndarray, K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixels (u, v) with depth z -> (N, 3) points in the optical frame. Inverse of
    u = fx X/Z + cx, v = fy Y/Z + cy."""
    v, u = np.nonzero(mask)
    Z = z[v, u]
    X = (u - K[0, 2]) * Z / K[0, 0]
    Y = (v - K[1, 2]) * Z / K[1, 1]
    return np.stack([X, Y, Z], axis=1).astype(np.float32)


def split_clouds(z_near, z_far, sigma, K, cam_h, cfg: RuleConfig = RuleConfig()):
    """-> (mark_points, clear_points), each (N, 3) float32 in the optical frame."""
    ok = np.isfinite(z_near) & (z_near > 0) & np.isfinite(sigma)
    h = pixel_heights(z_near, K, cam_h)
    obstacle = (h >= cfg.min_h) & (h <= cfg.max_h)
    mark = ok & obstacle & (z_near < cfg.cap) & (z_far < cfg.veto)
    clear = ok & (sigma < cfg.sigma_clear) & (z_near < cfg.cap)
    mark, clear = subsample(mark, cfg.stride), subsample(clear, cfg.stride)
    z_mark = z_near * np.exp(-cfg.k * sigma)                    # "could be as close as"
    return backproject(z_mark, K, mark), backproject(z_near, K, clear)


def plain_cloud(z_near, K, cap: float = 1.5, stride: int = 1):
    """Baseline (no uncertainty, no veto): every valid pixel within the cap. Nav2 applies the
    height band and marks + clears with all of them."""
    ok = np.isfinite(z_near) & (z_near > 0) & (z_near < cap)
    return backproject(z_near, K, subsample(ok, stride))
