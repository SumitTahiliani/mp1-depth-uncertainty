"""Eval harness: NYUv2 Eigen test (654 images), per-image metrics then mean.

Protocol (state this in the README):
  * prediction mu is upsampled to GT resolution, depth = exp(mu), clipped to [1e-3, 10] m
  * metrics only on `eval` pixels = valid depth in (1e-3, 10) AND Eigen crop
  * each metric is computed per image, then averaged over images
  * nll = Gaussian NLL of the GT log-depth under the predicted (mu, s), same
    eval pixels, per image then mean. Lower = better uncertainty AND accuracy.

Standalone:
    uv run python -m mp1.evaluate --ckpt runs/<name>/last.ckpt
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from mp1.data import NYUv2
from mp1.losses import gaussian_nll_loss
from mp1.metrics import depth_metrics


def amp_dtype() -> torch.dtype:
    """Mixed-precision dtype for this GPU. bfloat16 on Ampere+ (L4, RTX 4060);
    float16 on older GPUs (T4), which have no native bfloat16. float16 has a much
    smaller range, so TRAINING with it needs a GradScaler (see train.py)."""
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False) \
        else torch.float16


@torch.no_grad()
def evaluate(model, loader, device: str, max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    per_image: list[dict[str, float]] = []
    for bi, batch in enumerate(tqdm(loader, desc="eval", leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        image = batch["image"].to(device)
        gt = batch["depth"]
        with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
            mu, s = model(image, out_hw=gt.shape[-2:])
        mu, s = mu.float().cpu(), s.float().cpu()
        pred = torch.exp(mu).clamp(1e-3, 10.0)
        for i in range(pred.shape[0]):
            m = batch["eval"][i : i + 1]                       # (1,1,H,W)
            if m.any():
                rec = depth_metrics(pred[i, 0], gt[i, 0], m[0, 0])
                rec["nll"] = gaussian_nll_loss(mu[i : i + 1], s[i : i + 1],
                                               gt[i : i + 1], m).item()
                per_image.append(rec)
    model.train()
    return {k: float(np.mean([m[k] for m in per_image])) for k in per_image[0]}


def make_test_loader(data_root: str, image_hw=None, batch_size: int = 4, workers: int = 4,
                     split: str = "test", limit: int | None = None):
    """Full-frame, Eigen-masked eval loader. split="train" + limit=N gives a
    train-distribution check (labeled train frames come from training scenes)."""
    ds = NYUv2.labeled(data_root, split, image_hw=image_hw)
    if limit is not None:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)


def main() -> None:
    from mp1.model import DepthModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", default="data/nyuv2")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthModel(cfg["preset"], cfg["final_norm_on"])
    model.head.load_state_dict(ck["head"])
    model.to(dev)
    image_hw = tuple(cfg["image_hw"]) if cfg.get("image_hw") else None
    print(evaluate(model, make_test_loader(args.data_root, image_hw), dev))


if __name__ == "__main__":
    main()
