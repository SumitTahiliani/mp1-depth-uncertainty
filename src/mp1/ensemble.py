"""Deep ensemble of K trained heads on ONE shared frozen backbone, plus a per-pixel dump
for the uncertainty analysis (sparsification / AUSE / coverage / temperature).

Ensemble = mixture of K Gaussians in log-depth. Member k predicts N(mu_k, sigma_k^2):
    mu      = mean_k mu_k
    var_ale = mean_k sigma_k^2                 aleatoric: noise each member expects
    var_epi = mean_k mu_k^2 - mu^2 = var_k(mu_k)  epistemic: how much members DISAGREE
    var     = var_ale + var_epi                (law of total variance)
READ CAREFULLY: this mixture-variance formula is the one interview question here.
Members share the backbone (it's frozen and identical), so the backbone runs once
per image and only the 10.6M-param heads run K times. Known limitation: a shared
frozen backbone + 3 members UNDER-estimates epistemic uncertainty (members can only
disagree through their heads), so still fit a temperature T on the ensemble sigma.

Usage (Colab):
    python -m mp1.ensemble --ckpts runs/vitb_bnll/last.ckpt runs/vitb_bnll_s1/last.ckpt \
        runs/vitb_bnll_s2/last.ckpt --split val --dump runs/ens_val.npz
    # one ckpt = a single model through the same code path (for single-vs-ensemble):
    python -m mp1.ensemble --ckpts runs/vitb_bnll/last.ckpt --split val --dump runs/s0_val.npz
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from mp1.data import read_sync_pairs, split_sync_scenes
from mp1.evaluate import amp_dtype, evaluate, make_loader, make_test_loader
from mp1.head import DPTHead
from mp1.model import PRESETS, DepthModel


class EnsembleModel(nn.Module):
    """Same call signature as DepthModel: forward(image, out_hw) -> (mu, s), with s the
    log of the TOTAL mixture variance, so mp1.evaluate.evaluate() works unchanged.
    forward_parts() also returns the aleatoric / epistemic split."""

    def __init__(self, ckpt_paths: list[str]):
        super().__init__()
        cks = [torch.load(p, map_location="cpu", weights_only=False) for p in ckpt_paths]
        cfg = cks[0]["config"]
        for p, ck in zip(ckpt_paths, cks):
            assert ck["config"]["preset"] == cfg["preset"], f"{p}: different backbone"
        base = DepthModel(cfg["preset"], cfg["final_norm_on"])
        self.backbone = base.backbone
        _, features, out_channels = PRESETS[cfg["preset"]]
        self.heads = nn.ModuleList()
        for ck in cks:
            head = DPTHead(self.backbone.embed_dim, features, out_channels)
            head.load_state_dict(ck["head"])
            self.heads.append(head)
        self.cfg = cfg

    def members(self, image, out_hw=None):
        """Per-member outputs: mus, vars, each (K,B,1,H,W) at out_hw (default: input size)."""
        h, w = image.shape[-2:]
        feats = self.backbone(image)                            # backbone runs ONCE
        mus, vars_ = [], []
        for head in self.heads:
            mu_k, s_k = head(feats, out_hw=(h, w))
            mus.append(mu_k.float())
            vars_.append(torch.exp(s_k.float().clamp(-10, 10)))
        mus, vars_ = torch.stack(mus), torch.stack(vars_)
        if out_hw is not None and tuple(out_hw) != (h, w):
            K, B = mus.shape[:2]
            up = lambda t: F.interpolate(t.flatten(0, 1), size=out_hw, mode="bilinear",
                                         align_corners=False).unflatten(0, (K, B))
            mus, vars_ = up(mus), up(vars_)
        return mus, vars_

    def forward_parts(self, image, out_hw=None):
        """-> mu, var_ale, var_epi, each (B,1,H,W). Mixture of the K members."""
        mus, vars_ = self.members(image, out_hw)
        mu = mus.mean(0)
        var_ale = vars_.mean(0)
        var_epi = ((mus - mu) ** 2).mean(0)                     # divide by K (not K-1)
        return mu, var_ale, var_epi

    def forward(self, image, out_hw=None):
        mu, var_ale, var_epi = self.forward_parts(image, out_hw)
        return mu, torch.log(var_ale + var_epi)


@torch.no_grad()
def dump_pixels(model: EnsembleModel, loader, device: str, path: str,
                px_per_image: int = 2000, seed: int = 0) -> None:
    """Save a random sample of eval pixels to .npz for the uncertainty analysis.
    Fields (float32; N = sampled pixels, K = members):
      r        (N,)   ln(gt) - mu_star       residual in log-depth (theory-chat sign)
      sig_ale  (N,)   aleatoric std  = sqrt(mean_k sigma_k^2)
      sig_epi  (N,)   epistemic std  = sqrt(mean_k (mu_k - mu_star)^2); 0 for K = 1
      mus      (K,N)  member log-depth means   } inputs for YOUR ensemble_combine,
      sigmas   (K,N)  member stds              } to cross-check this file
      gt       (N,)   true depth in metres (per-bin breakdowns)
      img      (N,)   image index (int32) -> per-image analysis if wanted
    Total sigma: sqrt(sig_ale**2 + sig_epi**2). Per-pixel AbsRel: |exp(-r) - 1|.
    Sampling keeps the file small (600 imgs x 2000 px = 1.2M px).
    Same `eval` mask as the headline metrics. Pooled over pixels, so the AbsRel of
    these pixels differs slightly from the per-image-mean headline AbsRel."""
    model.eval()
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("r", "sig_ale", "sig_epi", "mus", "sigmas", "gt", "img")}
    idx = 0
    for batch in tqdm(loader, desc="dump", leave=False):
        image, gt = batch["image"].to(device), batch["depth"]
        with torch.autocast(device, dtype=amp_dtype(), enabled=device == "cuda"):
            mus, vars_ = model.members(image, out_hw=gt.shape[-2:])
        mus, sig = mus.float().cpu()[:, :, 0], vars_.float().cpu().sqrt()[:, :, 0]  # (K,B,H,W)
        for i in range(gt.shape[0]):
            m = batch["eval"][i, 0]
            n = int(m.sum())
            if n == 0:
                idx += 1
                continue
            pick = torch.from_numpy(rng.choice(n, size=min(px_per_image, n), replace=False))
            g = gt[i, 0][m][pick].numpy()
            mk = mus[:, i][:, m][:, pick].numpy()             # (K, n_pick)
            sk = sig[:, i][:, m][:, pick].numpy()
            mu = mk.mean(0)
            cols["r"].append(np.log(g) - mu)
            cols["sig_ale"].append(np.sqrt((sk ** 2).mean(0)))
            cols["sig_epi"].append(np.sqrt(((mk - mu) ** 2).mean(0)))
            cols["mus"].append(mk)
            cols["sigmas"].append(sk)
            cols["gt"].append(g)
            cols["img"].append(np.full(len(pick), idx, dtype=np.int32))
            idx += 1
    out = {k: np.concatenate(v, axis=-1).astype(np.int32 if k == "img" else np.float32)
           for k, v in cols.items()}
    np.savez_compressed(path, **out)
    print(f"saved {out['r'].size} pixels x {out['mus'].shape[0]} member(s) "
          f"from {idx} images -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--dump", default=None, help="write per-pixel .npz here")
    ap.add_argument("--px-per-image", type=int, default=2000)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--sync-root", default=None)
    ap.add_argument("--sync-filelist", default=None)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EnsembleModel(args.ckpts).to(dev)
    cfg = model.cfg
    ihw = tuple(cfg["image_hw"]) if cfg.get("image_hw") else None
    if args.split == "test":
        loader = make_test_loader(args.data_root or cfg["data_root"], ihw)
    else:
        pairs = read_sync_pairs(args.sync_root or cfg["sync_root"],
                                args.sync_filelist or cfg["sync_filelist"])
        _, val, _ = split_sync_scenes(pairs, cfg["val_frac"], cfg["split_seed"])
        loader = make_loader(val, ihw)

    print(f"{len(args.ckpts)} member(s), split={args.split}")
    print({k: round(float(v), 4) for k, v in evaluate(model, loader, dev).items()})
    if args.dump:
        dump_pixels(model, loader, dev, args.dump, args.px_per_image)


if __name__ == "__main__":
    main()
