"""Score a model on a folder of sim frames: depth accuracy, phantom rates, sigma calibration.

    uv run python -m mp1.sim_eval --frames data/sim/warehouse \
        --model nyu:floor=checkpoints/bnll_s0.ckpt,checkpoints/bnll_s1.ckpt,checkpoints/bnll_s2.ckpt \
        --model sim:none=checkpoints/sim_s0.ckpt,checkpoints/sim_s1.ckpt,checkpoints/sim_s2.ckpt

Each --model is  label:mode=ckpt,ckpt,...  with mode
  floor  NYU heads: x0.855 focal + floor-geometry scale (the best pre-fine-tune pipeline)
  none   sim-fine-tuned heads: raw output, no correction
Per model it prints (means over frames; GT < 10 m, GT used ONLY for scoring):
  AbsRel, delta1 | floor-scale s (should be ~1 for a model that learned the robot's camera)
  far / floor phantoms % and real obstacle px marked % at a 1.5 m cap (height band 5-50 cm)
  T_fit = sqrt(mean z^2) of the raw sigma on these frames, and +-1/2 sigma coverage after it.
Fit T on the TRAINING world's val frames, then use that T on the held-out world.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from mp1.ensemble import EnsembleModel
from mp1.scale_recovery import floor_scale
from mp1.sim_infer import marking_diagnostics, predict


def run(model, files, mode, cam_h, dev, max_frames):
    rows, zs = [], []
    for f in files[:max_frames]:
        d = np.load(f)
        rgb, gt, K = d["rgb"], d["depth"].astype(np.float32), d["K"]
        mu, va, ve, _, _ = predict(model, rgb, float(K[0, 0]), "scale" if mode == "floor" else "none", dev)
        s, _ = floor_scale(np.exp(mu), K, cam_h)
        if mode == "floor":
            mu = mu + math.log(s)
        sig = np.sqrt(va + ve)                                   # raw sigma (T = 1)
        valid = np.isfinite(gt) & (gt > 0.3) & (gt < 10.0)
        if valid.sum() < 100:
            continue
        p, g = np.exp(mu[valid]), gt[valid]
        m = marking_diagnostics(gt, mu, sig, K, cam_h, caps=(1.5,), verbose=False)[1.5]
        rows.append([np.mean(np.abs(p - g) / g), np.mean(np.maximum(p / g, g / p) < 1.25), s, *m])
        zs.append(((np.log(g) - mu[valid]) / sig[valid])[::20])
    r = np.array(rows, dtype=float)
    z = np.concatenate(zs)
    T = float(np.sqrt(np.mean(z ** 2)))
    return dict(n=len(r), absrel=np.nanmean(r[:, 0]), d1=np.nanmean(r[:, 1]), s=np.nanmedian(r[:, 2]),
                real=np.nanmean(r[:, 3]), far=np.nanmean(r[:, 4]), floor=np.nanmean(r[:, 5]), T=T,
                cov1=float(np.mean(np.abs(z) <= T)), cov2=float(np.mean(np.abs(z) <= 2 * T)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, help="folder of .npz from sim/collect_dataset.py")
    ap.add_argument("--model", action="append", required=True, help="label:mode=ckpt,ckpt,...")
    ap.add_argument("--val-only", action="store_true", help="use only the last 10%% (finetune's sim val)")
    ap.add_argument("--cam-height", type=float, default=0.24)
    ap.add_argument("--max-frames", type=int, default=300)
    a = ap.parse_args()
    files = sorted(Path(a.frames).glob("*.npz"))
    if a.val_only:
        files = files[-max(1, len(files) // 10):]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{len(files)} frames from {a.frames}\n")
    print(f"{'model':16s} {'n':>4s} {'AbsRel':>7s} {'d1':>6s} {'floor s':>8s} | @1.5 m: {'real':>5s} "
          f"{'far ph':>7s} {'floor ph':>8s} | {'T_fit':>6s} {'cov1':>5s} {'cov2':>5s}")
    for spec in a.model:
        label, rest = spec.split(":", 1)
        mode, ckpts = rest.split("=", 1)
        model = EnsembleModel(ckpts.split(",")).to(dev).eval()
        r = run(model, files, mode, a.cam_height, dev, a.max_frames)
        print(f"{label + ' (' + mode + ')':16s} {r['n']:4d} {r['absrel']:7.3f} {r['d1']:6.3f} {r['s']:8.3f} | "
              f"       {r['real']:5.1f} {r['far']:7.1f} {r['floor']:8.1f} | {r['T']:6.2f} {r['cov1']:5.3f} {r['cov2']:5.3f}")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
