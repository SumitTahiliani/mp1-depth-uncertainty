"""Fine-tune the ensemble heads on sim frames from the robot's own camera (DECISIONS #19).

Why: the NYU-trained heads learned NYU's camera (f 518.9, ~1.2 m high, rooms < 10 m).
On the TB4 (f 443.6 after upsampling, 0.24 m high, a 30 m warehouse) depth is ~2.8x off and
compressed (DECISIONS #16). Geometry fixed the scale, not the phantoms. Sim gives perfect
depth labels for free, so we teach the head the robot's viewpoint directly.

    uv run python -m mp1.finetune_sim --sim-dir data/sim/depot \
        --init checkpoints/bnll_s0.ckpt checkpoints/bnll_s1.ckpt checkpoints/bnll_s2.ckpt

For each member: load its NYU head, train (backbone frozen) on alternating steps
  sim step : a sim frame, 320x240 upsampled to 640x480 exactly as at deployment, target =
             sim depth at native 320x240 (valid 0.3-20 m), horizontal flip
  NYU step : a labeled NYUv2 train frame (795, random crop + flip) -> REPLAY, so the head
             keeps NYU and doesn't just memorise the depot
loss = beta-NLL (beta 0.5) on both, same as the original training. Saves checkpoints/sim_s<k>.ckpt
(head + config, loadable by EnsembleModel). Deploy with sim_infer / the node in mode "none":
no focal factor, no floor scale (floor_scale should now give s ~ 1: a free sanity check).
The last 10% of the sim frames (by file order = random poses) are held out as sim val.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from mp1.data import IMAGENET_MEAN, IMAGENET_STD, RAW_VALID_BOX, NYUv2
from mp1.evaluate import amp_dtype
from mp1.losses import gaussian_nll_loss
from mp1.model import DepthModel

SIM_MIN, SIM_MAX = 0.3, 20.0       # depth camera near clip; beyond 20 m = no useful label


class SimFrames(Dataset):
    """npz frames from sim/collect_dataset.py -> same dict keys as NYUv2 (image/depth/valid)."""

    def __init__(self, files: list[Path], train: bool):
        self.files, self.train = files, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        rgb = torch.from_numpy(d["rgb"]).float().permute(2, 0, 1) / 255.0      # (3,240,320)
        depth = torch.from_numpy(d["depth"].astype(np.float32))[None]           # (1,240,320)
        if self.train and np.random.rand() < 0.5:
            rgb, depth = rgb.flip(-1), depth.flip(-1)
        H, W = depth.shape[-2:]
        img = F.interpolate(rgb[None], size=(2 * H, 2 * W), mode="bilinear", align_corners=False)[0]
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        valid = torch.isfinite(depth) & (depth > SIM_MIN) & (depth < SIM_MAX)
        depth = torch.where(valid, depth, torch.ones_like(depth))
        return {"image": img, "depth": depth, "valid": valid}


def sim_split(sim_dir: str):
    files = sorted(Path(sim_dir).glob("*.npz"))
    n_val = max(1, len(files) // 10)
    return files[:-n_val], files[-n_val:]


def step_loss(model, batch, dev, beta):
    image = batch["image"].to(dev, non_blocking=True)
    gt, valid = batch["depth"].to(dev), batch["valid"].to(dev)
    with torch.autocast(dev, dtype=amp_dtype(), enabled=dev == "cuda"):
        mu, s = model(image, out_hw=gt.shape[-2:])
    return gaussian_nll_loss(mu.float(), s.float(), gt, valid, beta=beta)


@torch.no_grad()
def sim_val_absrel(model, dl, dev) -> float:
    model.eval()
    vals = []
    for b in dl:
        gt, valid = b["depth"].to(dev), b["valid"].to(dev)
        with torch.autocast(dev, dtype=amp_dtype(), enabled=dev == "cuda"):
            mu, _ = model(b["image"].to(dev), out_hw=gt.shape[-2:])
        pred = torch.exp(mu.float())
        for p, g, v in zip(pred, gt, valid):
            v = v & (g < 10.0)
            vals.append(((p[v] - g[v]).abs() / g[v]).mean().item())
    model.train()
    return float(np.mean(vals))


def finetune(init_ckpt: str, out_ckpt: Path, a, dev):
    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = DepthModel(cfg["preset"], cfg["final_norm_on"]).to(dev)
    model.head.load_state_dict(ck["head"])
    torch.manual_seed(cfg["seed"])

    tr_files, va_files = sim_split(a.sim_dir)
    sim_dl = DataLoader(SimFrames(tr_files, True), batch_size=a.batch_size, shuffle=True,
                        num_workers=a.workers, drop_last=True, persistent_workers=True)
    nyu = NYUv2.labeled(a.nyu_root, "train", crop_hw=(416, 544), train=True, pre_crop=RAW_VALID_BOX)
    nyu_dl = DataLoader(nyu, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                        drop_last=True, persistent_workers=True)
    val_dl = DataLoader(SimFrames(va_files, False), batch_size=a.batch_size, num_workers=a.workers)

    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2)
    total = a.epochs * len(sim_dl)
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))
    print(f"[{out_ckpt.name}] init {init_ckpt} | sim train {len(tr_files)} val {len(va_files)} | "
          f"NYU replay {len(nyu)} | {total} steps")
    print(f"  before: sim val AbsRel (raw, no scale fix) {sim_val_absrel(model, val_dl, dev):.3f}")

    model.train()
    nyu_it = iter(nyu_dl)
    for ep in range(a.epochs):
        t0, run_s, run_n = time.time(), 0.0, 0.0
        for i, sb in enumerate(sim_dl):
            try:
                nb = next(nyu_it)
            except StopIteration:
                nyu_it = iter(nyu_dl)
                nb = next(nyu_it)
            ls, ln = step_loss(model, sb, dev, a.beta), step_loss(model, nb, dev, a.beta)
            loss = ls + a.nyu_weight * ln
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run_s, run_n = run_s + ls.item(), run_n + ln.item()
        k = len(sim_dl)
        print(f"  epoch {ep}: sim loss {run_s / k:+.3f} | NYU loss {run_n / k:+.3f} | "
              f"sim val AbsRel {sim_val_absrel(model, val_dl, dev):.3f} | {(time.time() - t0) / 60:.1f} min")
    torch.save({"head": model.head.state_dict(), "config": {**cfg, "finetune_sim": vars(a)}}, out_ckpt)
    print(f"  saved {out_ckpt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-dir", default="data/sim/depot")
    ap.add_argument("--init", nargs="+", required=True, help="NYU member checkpoints")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--nyu-root", default="data/nyuv2")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--nyu-weight", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for k, init in enumerate(a.init):
        finetune(init, Path(a.out_dir) / f"sim_s{k}.ckpt", a, dev)


if __name__ == "__main__":
    main()
