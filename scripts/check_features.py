"""Exit check for Dec 16-18: DINOv3 features extracted on one NYUv2 batch.

Prints shapes/stats and saves a figure: RGB | GT depth | PCA of last-layer features.
A good PCA image shows clean object/region boundaries (wall vs floor vs furniture):
that is the signal the depth head will build on.

    uv run python scripts/check_features.py
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mp1.backbone import DINOV3_S, FrozenBackbone
from mp1.data import NYUv2


def pca_rgb(feat: torch.Tensor) -> torch.Tensor:
    """(C, h, w) features -> (h, w, 3) in [0,1], top-3 principal components as colour."""
    C, h, w = feat.shape
    X = feat.reshape(C, -1).T.float()            # (h*w, C)
    X = X - X.mean(0)
    _, _, V = torch.pca_lowrank(X, q=3)          # V: (C, 3)
    Y = X @ V                                    # (h*w, 3)
    Y = (Y - Y.min(0).values) / (Y.max(0).values - Y.min(0).values + 1e-8)
    return Y.reshape(h, w, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/nyuv2")
    ap.add_argument("--model-id", default=DINOV3_S)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="outputs/check_features.png")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = NYUv2.labeled(args.data_root, "test")
    batch = next(iter(DataLoader(ds, batch_size=args.batch_size, shuffle=False)))
    print(f"dataset: {len(ds)} test images | image {tuple(batch['image'].shape)} "
          f"| depth range {batch['depth'].min():.2f}-{batch['depth'].max():.2f} m "
          f"| valid {batch['valid'].float().mean():.1%} | eval {batch['eval'].float().mean():.1%}")

    bb = FrozenBackbone(args.model_id).to(dev)
    n_params = sum(p.numel() for p in bb.parameters()) / 1e6
    print(f"backbone: {args.model_id} | {n_params:.1f}M params | dim {bb.embed_dim} "
          f"| patch {bb.patch_size} | prefix tokens {bb.num_prefix} "
          f"| blocks {bb.model.config.num_hidden_layers}")

    x = batch["image"].to(dev)
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
        bb(x)                                    # warm-up
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        feats = bb(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    for k, f in zip(bb.layers, feats):
        print(f"  layer {k:2d}: {tuple(f.shape)}  mean {f.float().mean():+.3f}  std {f.float().std():.3f}")
    print(f"forward: {ms:.1f} ms for batch {x.shape[0]}"
          + (f" | peak GPU mem {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if dev == "cuda" else ""))

    # Figure: one row per image.
    n = x.shape[0]
    fig, axes = plt.subplots(n, 3, figsize=(12, 3 * n), squeeze=False)
    for i in range(n):
        pca = pca_rgb(feats[-1][i].cpu())
        pca_up = F.interpolate(pca.permute(2, 0, 1)[None], size=x.shape[-2:], mode="nearest")[0]
        axes[i, 0].imshow(batch["rgb"][i].permute(1, 2, 0))
        axes[i, 1].imshow(batch["depth"][i, 0], cmap="viridis")
        axes[i, 2].imshow(pca_up.permute(1, 2, 0))
        for a, t in zip(axes[i], ["RGB", "GT depth (m)", f"PCA layer {bb.layers[-1]}"]):
            a.set_title(t)
            a.axis("off")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=80)
    print("saved", args.out)


if __name__ == "__main__":
    main()
