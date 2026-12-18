"""Eval harness: per-image depth metrics + NLL, and per-depth-bin diagnostics.

Protocol (state this in the README):
  * full-frame input; mu upsampled to GT resolution; depth = exp(mu) clipped to [1e-3, 10] m
  * metrics on `eval` pixels = valid depth in (1e-3, 10) AND Eigen crop
  * abs_rel / rmse / delta1 / nll: per image, then mean over images
  * per-bin diagnostics (bins by GT depth, metres): POOLED over all pixels in the
    bin across the split (per-image bins are often empty). For each bin:
      absrel_<bin>, rmse_<bin>  how wrong we are at that range
      s_<bin>                   mean predicted log-variance at that range
      frac_<bin>                share of eval pixels in that bin
    "NLL gives up on far pixels" shows up as rmse_6-10 rising while s_6-10 rises.

Splits:
  * val  = scene-disjoint frames held out from the BTS training rooms (all tuning)
  * test = the 654 Eigen frames (FINAL tables only; never used to pick anything)

Final test numbers for a finished run:
    uv run python -m mp1.evaluate --ckpt runs/<name>/last.ckpt --split test
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mp1.data import RAW_VALID_BOX, NYUv2, read_sync_pairs, split_sync_scenes
from mp1.losses import gaussian_nll_loss
from mp1.metrics import depth_metrics

DEPTH_BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0)]


def amp_dtype() -> torch.dtype:
    """Mixed-precision dtype for this GPU. bfloat16 on Ampere+ (L4, RTX 4060);
    float16 on older GPUs (T4), which have no native bfloat16. float16 has a much
    smaller range, so TRAINING with it needs a GradScaler (see train.py)."""
    return torch.bfloat16 if torch.cuda.is_available() and \
        torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


@torch.no_grad()
def evaluate(model, loader, device: str) -> dict[str, float]:
    model.eval()
    per_image: list[dict[str, float]] = []
    # pooled per-bin accumulators: [sum |e|/gt, sum e^2, sum s, pixel count]
    acc = {b: np.zeros(4) for b in DEPTH_BINS}

    for batch in tqdm(loader, desc="eval", leave=False):
        image, gt = batch["image"].to(device), batch["depth"]
        with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
            mu, s = model(image, out_hw=gt.shape[-2:])
        mu, s = mu.float().cpu(), s.float().cpu()
        pred = torch.exp(mu).clamp(1e-3, 10.0)

        for i in range(pred.shape[0]):
            m = batch["eval"][i : i + 1]                       # (1,1,H,W)
            if not m.any():
                continue
            rec = depth_metrics(pred[i, 0], gt[i, 0], m[0, 0])
            rec["nll"] = gaussian_nll_loss(mu[i : i + 1], s[i : i + 1], gt[i : i + 1], m).item()
            per_image.append(rec)

        msk = batch["eval"]
        g, p, sv = gt[msk], pred[msk], s.clamp(-10, 10)[msk]
        for lo, hi in DEPTH_BINS:
            sel = (g >= lo) & (g < hi)
            if sel.any():
                e = p[sel] - g[sel]
                acc[(lo, hi)] += [(e.abs() / g[sel]).sum().item(), (e ** 2).sum().item(),
                                  sv[sel].sum().item(), sel.sum().item()]

    model.train()
    out = {k: float(np.mean([r[k] for r in per_image])) for k in per_image[0]}
    total = sum(a[3] for a in acc.values())
    for (lo, hi), (sabs, ssq, ss, n) in acc.items():
        if n > 0:
            tag = f"{lo:g}-{hi:g}"
            out.update({f"absrel_{tag}": sabs / n, f"rmse_{tag}": (ssq / n) ** 0.5,
                        f"s_{tag}": ss / n, f"frac_{tag}": n / total})
    return out


@torch.no_grad()
def precise_bn(model, train_pairs, n_batches: int, crop_hw, image_hw, device: str,
               batch_size: int = 8, workers: int = 4) -> None:
    """Re-estimate the head's BatchNorm running stats as a plain average over
    `n_batches` training batches (the "precise BN" trick from Detectron).

    Why: during training, running stats are an EMA (momentum 0.1), so they mostly
    reflect the last ~10 batches of the epoch. The eval result then depends on
    which batches happened to come last. No weights change here; only the
    running mean/var buffers are recomputed.
    READ CAREFULLY: momentum=None turns the EMA into a cumulative average."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None
    ds = NYUv2(train_pairs, crop_hw=crop_hw, train=True, pre_crop=RAW_VALID_BOX,
               image_hw=image_hw)
    g = torch.Generator().manual_seed(123)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g,
                        num_workers=workers, drop_last=True)
    model.train()                      # head BN uses batch stats; backbone stays eval
    for i, batch in enumerate(tqdm(loader, total=n_batches, desc="precise-bn", leave=False)):
        if i >= n_batches:
            break
        with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
            model(batch["image"].to(device))
    model.eval()


def make_loader(pairs_or_ds, image_hw=None, batch_size: int = 4, workers: int = 4) -> DataLoader:
    """Full frame (480x640), no crop, no augmentation: the same view for val and test."""
    ds = pairs_or_ds if isinstance(pairs_or_ds, NYUv2) else NYUv2(pairs_or_ds, image_hw=image_hw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)


def make_test_loader(data_root: str, image_hw=None, **kw) -> DataLoader:
    return make_loader(NYUv2.labeled(data_root, "test", image_hw=image_hw), **kw)


def main() -> None:
    from mp1.model import DepthModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data-root", default=None, help="override the run's labeled root")
    ap.add_argument("--sync-root", default=None, help="override the run's sync root (val)")
    ap.add_argument("--sync-filelist", default=None)
    ap.add_argument("--precise-bn", type=int, default=0, metavar="N",
                    help="recompute head BN stats over N train batches before eval (0 = off)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthModel(cfg["preset"], cfg["final_norm_on"])
    model.head.load_state_dict(ck["head"])
    model.to(dev)
    ihw = tuple(cfg["image_hw"]) if cfg.get("image_hw") else None

    pairs = read_sync_pairs(args.sync_root or cfg["sync_root"],
                            args.sync_filelist or cfg["sync_filelist"])
    train_pairs, val, _ = split_sync_scenes(pairs, cfg["val_frac"], cfg["split_seed"])
    if args.precise_bn:
        precise_bn(model, train_pairs, args.precise_bn, tuple(cfg["crop_hw"]), ihw, dev)
    if args.split == "test":
        loader = make_test_loader(args.data_root or cfg["data_root"], ihw)
    else:
        loader = make_loader(val, ihw)
    print({k: round(v, 4) for k, v in evaluate(model, loader, dev).items()})


if __name__ == "__main__":
    main()
