"""Run the trained (ensemble) depth model OFFLINE on Gazebo frames saved by
sim/capture_frame.py, and compare with the sim's ground-truth depth.

    uv run python -m mp1.sim_infer --frames outputs/sim_frames/pole_1m.npz outputs/sim_frames/pole_3m.npz \
        --ckpts checkpoints/bnll_s0.ckpt checkpoints/bnll_s1.ckpt checkpoints/bnll_s2.ckpt \
        --temperature 2.04 --focal scale none resize

Focal normalisation (DECISIONS #12). NYU's camera has f = 518.86 px at 640x480. The
network learned "an object this many pixels tall is this far away" for THAT focal
length. The TB4 sim camera has fx = 221.8 at 320x240.
  none   upsample 320x240 -> 640x480 (f becomes 443.6) and trust the output as is.
         Expect depth ~17% too FAR (objects look smaller than NYU objects at the same distance).
  scale  same input, then multiply depth by f_eff / 518.86 = 0.855
         (in log space: mu += ln 0.855). Cheap; the usual fix.
  resize resize the input so f_eff ≈ 518.86 (320x240 -> 752x560, multiple of 16),
         so the network sees NYU-like apparent sizes; residual factor applied after.
  floor  'scale', then rescale by the FLOOR GEOMETRY (mp1.scale_recovery, DECISIONS #16):
         s = median(fy*h/(v-cy) / pred) over floor pixels, h = --cam-height (robot TF /
         URDF, not GT). Fixes the camera-height domain gap; no ground truth used.
         Compare its s with the oracle s* (which DOES use GT): close = the fix works.
  floorfit  'scale', then the RANGE-DEPENDENT floor fit ln Z = a + b ln Z_pred
         (mp1.scale_recovery.floor_fit). b > 1 stretches far depths (undoes compression).
         sigma is multiplied by b too (Var(a + b mu) = b^2 Var(mu)).
READ CAREFULLY: why depth scales with f. An object of height H at depth Z spans
f*H/Z pixels. Same pixel size with a smaller f means a SMALLER Z. The network only
sees pixels, so it reads "small" as "far": Z_pred = Z_true * 518.86 / f_eff.

Per frame and mode it prints: AbsRel / delta1 vs GT (GT < 5 m cap), median(pred/true)
(≈1.17 uncorrected, ≈1.0 if the 0.855 fix is right) overall and per left/centre/right third, and the OBSTACLE pixel (nearest GT in the centre 11x11
patch = the pole): GT, prediction, sigma (after T, as ±%), z = r/sigma, and the
percentile of that sigma within the frame (high = sigma flags it).
Figure per frame: rgb | GT | pred | |log error| | sigma | z.
"""

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from mp1.data import IMAGENET_MEAN, IMAGENET_STD
from mp1.ensemble import EnsembleModel
from mp1.evaluate import amp_dtype
from mp1.scale_recovery import floor_fit, floor_scale

NYU_F = 518.8579          # NYU Kinect fx at 640x480
MAX_DEPTH = 10.0          # training range (plots)
CAP = 5.0                 # validation cap: costmap range, and inside NYU's range


def round16(x: float) -> int:
    return int(round(x / 16.0)) * 16


@torch.no_grad()
def predict(model, rgb: np.ndarray, fx: float, mode: str, device: str):
    """rgb (H,W,3) uint8 -> mu, var_ale, var_epi at the ORIGINAL HxW, plus the
    focal factor that was applied. mu is log-depth AFTER focal correction."""
    H, W = rgb.shape[:2]
    if mode == "resize":
        s = NYU_F / fx
        in_hw = (round16(H * s), round16(W * s))
    else:                                   # none / scale: plain 2x upsample, like NYU size
        in_hw = (round16(H * 480 / H), round16(W * 640 / W))
    f_eff = fx * in_hw[1] / W               # focal length the network effectively sees
    factor = 1.0 if mode == "none" else f_eff / NYU_F      # 'floor' starts from 'scale'

    x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255.0
    x = F.interpolate(x, size=in_hw, mode="bilinear", align_corners=False)
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
        mu, va, ve = model.forward_parts(x, out_hw=(H, W))
    mu = mu.float().cpu()[0, 0].numpy() + math.log(factor)
    return mu, va.float().cpu()[0, 0].numpy(), ve.float().cpu()[0, 0].numpy(), in_hw, factor


def camera_height_from_floor(gt: np.ndarray, K: np.ndarray) -> float:
    """Diagnostic: a floor pixel at row v (below the principal point cy) with depth Z
    sits h = Z * (v - cy) / fy below the camera, if the camera is level (zero pitch).
    Median over the bottom rows, away from the centre (where the pole is)."""
    H, W = gt.shape
    fy, cy = K[1, 1], K[1, 2]
    rows = np.arange(int(cy) + 20, H)
    cols = np.r_[0:W // 2 - 20, W // 2 + 20:W]
    Z = gt[np.ix_(rows, cols)]
    h = Z * (rows[:, None] - cy) / fy
    return float(np.median(h[np.isfinite(h)]))


def oracle_scaled_absrel(gt, pred):
    """Diagnostic ONLY (uses GT): rescale the prediction by its best single factor
    s* = median(gt/pred). If AbsRel drops a lot, the SHAPE is right and only the global
    SCALE is wrong; if it stays high, the structure itself is wrong."""
    valid = np.isfinite(gt) & (gt > 0.1) & (gt < CAP)
    g, p = gt[valid], pred[valid]
    s = float(np.median(g / p))
    return s, float(np.mean(np.abs(p * s - g) / g))


def analyse(name, rgb, gt, mu, sigma, out_png, title):
    pred = np.exp(mu)
    valid = np.isfinite(gt) & (gt > 0.1) & (gt < CAP)        # floor + near walls/objects
    g, p = gt[valid], pred[valid]
    absrel = float(np.mean(np.abs(p - g) / g))
    delta1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    ratio = float(np.median(p / g))                          # ≈1.17 uncorrected, ≈1.0 corrected
    # FOV check: does pred/true drift toward the left/right edges?
    cols = np.arange(gt.shape[1])[None, :].repeat(gt.shape[0], 0)
    thirds = np.array_split(np.arange(gt.shape[1]), 3)
    ratio_lcr = [float(np.median(pred[valid & np.isin(cols, t)] / gt[valid & np.isin(cols, t)]))
                 if (valid & np.isin(cols, t)).any() else float("nan") for t in thirds]
    r = np.log(np.where(valid, gt, 1.0)) - mu
    z = np.where(valid, r / sigma, np.nan)

    H, W = gt.shape
    cy, cx = H // 2, W // 2
    patch = np.where(np.isfinite(gt), gt, np.inf)[cy - 5:cy + 6, cx - 5:cx + 6]
    py, px = np.unravel_index(np.argmin(patch), patch.shape)
    py, px = py + cy - 5, px + cx - 5
    pct = float((sigma[valid] < sigma[py, px]).mean() * 100)
    obst = dict(gt=float(gt[py, px]), pred=float(pred[py, px]),
                sigma_pct=float(100 * (math.exp(sigma[py, px]) - 1)),
                z=float(z[py, px]), sigma_percentile=pct)

    fig, ax = plt.subplots(1, 6, figsize=(24, 3.6))
    vmax = MAX_DEPTH
    panels = [(rgb, None, "rgb"), (np.where(np.isfinite(gt), gt, np.nan), "viridis", "GT depth (m)"),
              (pred, "viridis", "pred depth (m)"), (np.abs(r) * valid, "magma", "|log error|"),
              (sigma, "magma", "sigma (log, after T)"), (z, "coolwarm", "z = r / sigma")]
    for a, (img, cmap, t) in zip(ax, panels):
        kw = {}
        if t.startswith(("GT", "pred")):
            kw = dict(vmin=0, vmax=vmax)
        elif t.startswith("z"):
            kw = dict(vmin=-4, vmax=4)
        im = a.imshow(img, cmap=cmap, **kw)
        a.plot(px, py, "c+", ms=12, mew=2)
        a.set_title(t)
        a.axis("off")
        if cmap:
            fig.colorbar(im, ax=a, fraction=0.035)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return dict(abs_rel=absrel, delta1=delta1, median_pred_over_true=ratio,
                ratio_left_centre_right=ratio_lcr, obstacle=obst)


def marking_diagnostics(gt, mu, sigma, K, cam_h, caps=(1.0, 1.5, 2.0, 2.5), min_h=0.05, max_h=0.5,
                        verbose=True):
    """Evidence for the costmap rule (DECISIONS #16/#18), using GT ONLY to score.
    Each pixel's predicted 3D point has height above the floor
        height = cam_h - Z * (v - cy) / fy          (level camera; v - cy > 0 = below centre)
    A costmap marks it if  min_h <= height <= max_h  and  Z < cap  (Nav2 min/max_obstacle_height:
    TB4 is ~0.35 m tall, so points above ~0.5 m can't hit it).  Two ways that goes wrong:
      far phantom   GT says far (> 5 m, or no return) but pred < cap  -> fake wall at ~cap
      floor phantom GT says floor (GT height < min_h) but the predicted point floats above
                    min_h, because pred < GT along the ray:  height = h * (1 - Z_pred/Z_gt),
                    so with h = 0.24, min_h = 0.05 -> any floor pixel predicted > 21% too
                    close marks.
    Also prints the sigma distribution (log units, after T) to pick the sigma threshold."""
    H, W = gt.shape
    fy, cy = K[1, 1], K[1, 2]
    pred = np.exp(mu)
    v = np.arange(H)[:, None] - cy
    h_pred = cam_h - pred * v / fy
    gtf = np.where(np.isfinite(gt), gt, np.inf)
    h_gt = cam_h - np.where(np.isfinite(gtf), gtf, 0.0) * v / fy
    far = gtf > 5.0
    floor = np.isfinite(gtf) & (gtf <= 5.0) & (h_gt < min_h)
    sig_pct = np.percentile(sigma, [50, 90, 99])
    if verbose:
        print(f"{'':10s} sigma (log, after T) p50/p90/p99 = "
          + "/".join(f"{s:.2f}" for s in sig_pct)
          + "   [±% = exp(sigma)-1: " + "/".join(f"{100*(math.exp(s)-1):.0f}%" for s in sig_pct) + "]")
    out = {}
    for cap in caps:
        marks = (h_pred >= min_h) & (h_pred <= max_h) & (pred < cap)
        real = np.isfinite(gtf) & (gtf < cap) & (h_gt >= min_h) & (h_gt <= max_h)   # true obstacles in range
        fp_far, fp_floor = marks & far, marks & floor
        hi = sigma > sig_pct[1]
        n_ph = fp_far.sum() + fp_floor.sum()
        if verbose:
            print(f"{'':10s} cap {cap:.1f} m: real obstacle px marked {marks[real].mean()*100 if real.any() else float('nan'):5.1f}% | far phantoms "
              f"{fp_far.sum()/max(far.sum(),1)*100:5.1f}% of far px | floor phantoms "
              f"{fp_floor.sum()/max(floor.sum(),1)*100:5.1f}% of floor px | phantoms with sigma>p90: "
              f"{((fp_far | fp_floor) & hi).sum()/max(n_ph,1)*100:4.0f}%")
        out[cap] = (marks[real].mean() * 100 if real.any() else float("nan"),
                    fp_far.sum() / max(far.sum(), 1) * 100, fp_floor.sum() / max(floor.sum(), 1) * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--temperature", type=float, default=1.0, help="VAL-fitted T for this model")
    ap.add_argument("--focal", nargs="+", default=["scale"], choices=["none", "scale", "resize", "floor", "floorfit"])
    ap.add_argument("--cam-height", type=float, default=0.24,
                    help="camera height above the floor (m), for --focal floor. From the robot's "
                         "TF/URDF; 0.24 m for the TB4 sim (cross-checked against the GT floor)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EnsembleModel(args.ckpts).to(dev).eval()
    summary = []                                   # one row per (frame, mode), printed at the end
    for fpath in args.frames:
        d = np.load(fpath)
        rgb, gt, fx = d["rgb"], d["depth"].astype(np.float32), float(d["K"][0, 0])
        print(f"{Path(fpath).stem}: camera height from GT floor ≈ "
              f"{camera_height_from_floor(gt, d['K']):.3f} m (NYU handheld Kinect: ~1-1.5 m)")
        for mode in args.focal:
            base = "scale" if mode in ("floor", "floorfit") else mode
            mu, va, ve, in_hw, factor = predict(model, rgb, fx, base, dev)
            b_fit, dial = 1.0, ""
            if mode == "floor":
                # global scale in log space = a shift of mu; sigma (log units) is unchanged
                s_floor, n_floor = floor_scale(np.exp(mu), d["K"], args.cam_height)
                mu = mu + math.log(s_floor)
                factor *= s_floor
                dial = f"s={s_floor:.3f}"
                print(f"{'':10s} floor  s={s_floor:.3f} from {n_floor} floor pixels (h={args.cam_height} m)")
            if mode == "floorfit":
                a_fit, b_fit, n_fit = floor_fit(np.exp(mu), d["K"], args.cam_height)
                mu = a_fit + b_fit * mu
                dial = f"b={b_fit:.2f}"
                print(f"{'':10s} floorfit a={a_fit:.3f} b={b_fit:.3f} (e^a={math.exp(a_fit):.3f}) "
                      f"from {n_fit} floor pixels; 1 m / 3 m / 10 m pred -> "
                      + " / ".join(f"{math.exp(a_fit + b_fit * math.log(z)):.2f}" for z in (1, 3, 10)) + " m")
            sigma = b_fit * args.temperature * np.sqrt(va + ve)
            name = Path(fpath).stem
            out_png = Path(fpath).with_name(f"{name}_{mode}.png")
            res = analyse(name, rgb, gt, mu, sigma, out_png,
                          f"{name} | focal={mode} (input {in_hw[1]}x{in_hw[0]}, factor {factor:.3f}) "
                          f"| K={len(args.ckpts)} T={args.temperature}")
            o = res["obstacle"]
            s_star, absrel_star = oracle_scaled_absrel(gt, np.exp(mu))
            print(f"{name:10s} {mode:6s} in {in_hw[1]}x{in_hw[0]} factor {factor:.3f} | "
                  f"AbsRel {res['abs_rel']:.3f} d1 {res['delta1']:.3f} "
                  f"pred/true {res['median_pred_over_true']:.3f} "
                  f"(L/C/R {'/'.join(f'{v:.2f}' for v in res['ratio_left_centre_right'])}) | obstacle: gt {o['gt']:.2f} m "
                  f"pred {o['pred']:.2f} m sigma ±{o['sigma_pct']:.0f}% z {o['z']:+.1f} "
                  f"(sigma pct-ile {o['sigma_percentile']:.0f}) -> {out_png}")
            print(f"{'':10s} {mode:6s} oracle scale s*={s_star:.3f} -> AbsRel after s* {absrel_star:.3f}")
            m = {}
            if mode in ("floor", "floorfit"):
                m = marking_diagnostics(gt, mu, sigma, d["K"], args.cam_height)
            summary.append((name, mode, dial, res["abs_rel"], o["gt"], o["pred"], m))

    # compact table: what to read first when there are many frames
    def fmt(m, cap):
        return " / ".join(f"{v:4.0f}" for v in m[cap]) if cap in m else "      -       "
    print("\nSUMMARY   marks @cap = real obstacle px marked / far phantoms / floor phantoms (%)")
    print(f"{'frame':14s} {'mode':8s} {'dial':8s} {'AbsRel':>6s}  {'centre gt->pred':>16s}   "
          f"{'@1.5 m':>16s}   {'@2.0 m':>16s}")
    for name, mode, dial, ar, g, pr, m in summary:
        print(f"{name:14s} {mode:8s} {dial:8s} {ar:6.3f}  {g:6.2f} -> {pr:5.2f} m   {fmt(m, 1.5):>16s}   {fmt(m, 2.0):>16s}")


if __name__ == "__main__":
    main()
