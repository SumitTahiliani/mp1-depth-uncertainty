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
READ CAREFULLY: why depth scales with f. An object of height H at depth Z spans
f*H/Z pixels. Same pixel size with a smaller f means a SMALLER Z. The network only
sees pixels, so it reads "small" as "far": Z_pred = Z_true * 518.86 / f_eff.

Per frame and mode it prints: AbsRel / delta1 vs GT (GT < 10 m), median(gt/pred)
(≈1 if the scale is right), and the OBSTACLE pixel (nearest GT in the centre 11x11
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

NYU_F = 518.8579          # NYU Kinect fx at 640x480
MAX_DEPTH = 10.0          # training range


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
    factor = 1.0 if mode == "none" else f_eff / NYU_F

    x = torch.from_numpy(rgb).float().permute(2, 0, 1)[None] / 255.0
    x = F.interpolate(x, size=in_hw, mode="bilinear", align_corners=False)
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).to(device)
    with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
        mu, va, ve = model.forward_parts(x, out_hw=(H, W))
    mu = mu.float().cpu()[0, 0].numpy() + math.log(factor)
    return mu, va.float().cpu()[0, 0].numpy(), ve.float().cpu()[0, 0].numpy(), in_hw, factor


def analyse(name, rgb, gt, mu, sigma, out_png, title):
    pred = np.exp(mu)
    valid = np.isfinite(gt) & (gt > 0.1) & (gt < MAX_DEPTH)
    g, p = gt[valid], pred[valid]
    absrel = float(np.mean(np.abs(p - g) / g))
    delta1 = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    ratio = float(np.median(g / p))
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
    return dict(abs_rel=absrel, delta1=delta1, median_gt_over_pred=ratio, obstacle=obst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--temperature", type=float, default=1.0, help="VAL-fitted T for this model")
    ap.add_argument("--focal", nargs="+", default=["scale"], choices=["none", "scale", "resize"])
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EnsembleModel(args.ckpts).to(dev).eval()
    for fpath in args.frames:
        d = np.load(fpath)
        rgb, gt, fx = d["rgb"], d["depth"].astype(np.float32), float(d["K"][0, 0])
        for mode in args.focal:
            mu, va, ve, in_hw, factor = predict(model, rgb, fx, mode, dev)
            sigma = args.temperature * np.sqrt(va + ve)
            name = Path(fpath).stem
            out_png = Path(fpath).with_name(f"{name}_{mode}.png")
            res = analyse(name, rgb, gt, mu, sigma, out_png,
                          f"{name} | focal={mode} (input {in_hw[1]}x{in_hw[0]}, factor {factor:.3f}) "
                          f"| K={len(args.ckpts)} T={args.temperature}")
            o = res["obstacle"]
            print(f"{name:10s} {mode:6s} in {in_hw[1]}x{in_hw[0]} factor {factor:.3f} | "
                  f"AbsRel {res['abs_rel']:.3f} d1 {res['delta1']:.3f} "
                  f"median gt/pred {res['median_gt_over_pred']:.3f} | obstacle: gt {o['gt']:.2f} m "
                  f"pred {o['pred']:.2f} m sigma ±{o['sigma_pct']:.0f}% z {o['z']:+.1f} "
                  f"(sigma pct-ile {o['sigma_percentile']:.0f}) -> {out_png}")


if __name__ == "__main__":
    main()
