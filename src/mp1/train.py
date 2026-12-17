"""Train the DPT head on a frozen backbone.

Config = the argparse defaults below; every run saves its full config to
runs/<name>/config.json, so a run is reproducible from that file alone.

Logging: one JSON line per epoch in runs/<name>/log.jsonl:
  * train_loss       the optimised loss (NLL / SILog), averaged over the epoch
  * train_mu_logmse  mean (mu - log gt)^2 on training batches: accuracy of mu
                     ALONE, comparable across losses (NLL's value isn't)
  * val metrics      scene-disjoint val split (rooms held out from training)
  * train_* metrics  a fixed subset of training frames, scored exactly like val
The 654 Eigen test frames are NOT touched during training: final tables come from
`python -m mp1.evaluate --split test` on the finished run. We report the LAST
epoch, never the best one.

Checkpointing: runs/<name>/last.ckpt after every epoch (head weights, optimizer,
scheduler, epoch). Re-running the same command with --resume continues from it,
which is what you do after a Colab disconnect.

Examples:
    # laptop smoke test (few steps, small set)
    uv run python -m mp1.train --name smoke --train-data labeled --epochs 1 --max-steps 20
    # main run on Colab L4
    python -m mp1.train --name vitb_nll --preset dinov3_vitb16 --train-data sync \
        --sync-root /content/data/sync --runs-dir /content/drive/MyDrive/mp1_runs
"""

import argparse
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mp1.data import RAW_VALID_BOX, NYUv2, read_sync_pairs, room_id, split_sync_scenes
from mp1.evaluate import amp_dtype, evaluate, make_loader
from mp1.losses import gaussian_nll_loss, silog_loss
from mp1.model import DepthModel


@dataclass
class Config:
    name: str = "debug"
    preset: str = "dinov3_vits16"         # see mp1.model.PRESETS
    final_norm_on: str = "last"           # "last" | "all"  (normalisation ablation)
    loss: str = "nll"                     # "nll" | "silog"
    beta: float = 0.0                     # beta-NLL weight (0 = plain NLL)
    silog_lambda: float = 0.85
    train_data: str = "sync"              # "sync" (~24k raw) | "labeled" (795)
    data_root: str = "data/nyuv2"         # labeled PNGs (train + test)
    sync_root: str = "data/sync"
    sync_filelist: str = "data/nyudepthv2_train_files_with_gt.txt"
    crop_hw: tuple[int, int] = (416, 544) # train crop; multiples of 16
    image_hw: tuple[int, int] | None = None  # DINOv2 ablation: (420, 560)
    epochs: int = 10
    batch_size: int = 8
    lr: float = 2e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 500
    workers: int = 8
    seed: int = 0
    max_steps: int | None = None          # cap steps per epoch (smoke tests)
    runs_dir: str = "runs"
    resume: bool = False
    val_frac: float = 0.1                 # share of ROOMS held out for validation
    split_seed: int = 0                   # fixed -> every run sees the same split
    val_max_frames: int = 600
    train_eval_n: int = 300               # training frames scored like val (0 = off)
    mu_warmup_epochs: int = 0             # NLL only: train mu with SILog for the first k epochs


def parse_args() -> Config:
    ap = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            ap.add_argument(flag, action="store_true")
        elif isinstance(v, tuple) or k == "image_hw":
            ap.add_argument(flag, type=int, nargs=2, default=v)
        elif v is None:
            ap.add_argument(flag, type=int, default=None)
        else:
            ap.add_argument(flag, type=type(v), default=v)
    return Config(**vars(ap.parse_args()))


def build_datasets(cfg: Config):
    """Returns (train_ds, val_pairs, train_eval_pairs). Val rooms come from the BTS
    list in BOTH modes, so the 795-frame ablation is scored on the same val set."""
    ihw = tuple(cfg.image_hw) if cfg.image_hw else None
    kw = dict(crop_hw=tuple(cfg.crop_hw), train=True, image_hw=ihw)
    pairs = read_sync_pairs(cfg.sync_root, cfg.sync_filelist)
    train_pairs, val_pairs, train_eval = split_sync_scenes(
        pairs, cfg.val_frac, cfg.split_seed, cfg.val_max_frames, cfg.train_eval_n)
    if cfg.train_data == "sync":
        return NYUv2(train_pairs, pre_crop=RAW_VALID_BOX, **kw), val_pairs, train_eval

    # 795 labeled frames: drop any from val rooms (needs splits/nyuv2_labeled_scenes.txt)
    labeled = NYUv2.labeled(cfg.data_root, "train", pre_crop=RAW_VALID_BOX, **kw)
    scenes_file = Path("splits/nyuv2_labeled_scenes.txt")
    if scenes_file.exists():
        scene = dict(l.split() for l in scenes_file.read_text().splitlines())
        val_rooms = {room_id(p[0]) for p in val_pairs}
        labeled.pairs = [p for p in labeled.pairs
                         if re.sub(r"[a-z]+$", "", scene[p[0].stem]) not in val_rooms]
    else:
        print("WARNING: no splits/nyuv2_labeled_scenes.txt -> labeled train may overlap val rooms")
    return labeled, val_pairs, []


def compute_loss(cfg: Config, mu, s, batch, device, epoch: int):
    gt, valid = batch["depth"].to(device), batch["valid"].to(device)
    mu, s = mu.float(), s.float()          # losses in fp32 (exp/log under bf16 is lossy)
    if cfg.loss == "nll" and epoch >= cfg.mu_warmup_epochs:
        return gaussian_nll_loss(mu, s, gt, valid, beta=cfg.beta)
    return silog_loss(mu, gt, valid, lam=cfg.silog_lambda)


@torch.no_grad()
def mu_logmse(mu, batch, device) -> float:
    """(mu - log gt)^2 over valid pixels: mu's accuracy, independent of the loss used."""
    gt, valid = batch["depth"].to(device), batch["valid"].to(device)
    return ((mu.float()[valid] - torch.log(gt[valid])) ** 2).mean().item()


def main() -> None:
    cfg = parse_args()
    torch.manual_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(cfg.runs_dir) / cfg.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    train_ds, val_pairs, train_eval_pairs = build_datasets(cfg)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.workers, drop_last=True, pin_memory=True,
                          persistent_workers=cfg.workers > 0)
    ihw = tuple(cfg.image_hw) if cfg.image_hw else None
    ew = min(cfg.workers, 4)
    val_dl = make_loader(val_pairs, ihw, workers=ew)
    train_eval_dl = make_loader(train_eval_pairs, ihw, workers=ew) if train_eval_pairs else None

    model = DepthModel(cfg.preset, cfg.final_norm_on).to(dev)
    params = model.trainable_parameters()
    print(f"train {len(train_ds)} imgs | val {len(val_pairs)} imgs (held-out rooms) | "
          f"trainable params {sum(p.numel() for p in params):,}")

    steps_per_epoch = min(len(train_dl), cfg.max_steps or len(train_dl))
    total = cfg.epochs * steps_per_epoch
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    # linear warmup, then cosine decay to 0. Warmup is capped at 10% of the run so
    # short runs (smoke tests) still reach a useful learning rate.
    warmup = min(cfg.warmup_steps, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup)
                                              * 0.5 * (1 + math.cos(math.pi * min(t, total) / total)))

    # float16 (T4) needs loss scaling so tiny gradients don't underflow to 0.
    # With bfloat16 (L4, 4060) the scaler is disabled and every call is a no-op.
    dtype = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda" and dtype == torch.float16)
    print(f"mixed precision: {dtype} | grad scaler: {scaler.is_enabled()}")

    start_epoch = 0
    ckpt_path = run / "last.ckpt"
    if cfg.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        print(f"resumed from epoch {ck['epoch']}")

    model.train()
    for epoch in range(start_epoch, cfg.epochs):
        t0, running, running_mse = time.time(), 0.0, 0.0
        pbar = tqdm(train_dl, total=steps_per_epoch, desc=f"epoch {epoch}")
        for step, batch in enumerate(pbar):
            if step >= steps_per_epoch:
                break
            image = batch["image"].to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=dtype, enabled=dev == "cuda"):
                mu, s = model(image, out_hw=batch["depth"].shape[-2:])
            loss = compute_loss(cfg, mu, s, batch, dev, epoch)
            running_mse += mu_logmse(mu, batch, dev)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                       # clip the TRUE gradients
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)                           # skips the step if grads hit inf
            scaler.update()
            sched.step()
            running += loss.item()
            pbar.set_postfix(loss=f"{running / (step + 1):.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")

        val = evaluate(model, val_dl, dev)
        rec = {"epoch": epoch, "train_loss": running / steps_per_epoch,
               "train_mu_logmse": running_mse / steps_per_epoch,
               "minutes": (time.time() - t0) / 60, **val}
        if train_eval_dl is not None:
            rec.update({f"train_{k}": v for k, v in evaluate(model, train_eval_dl, dev).items()})
        print(json.dumps(rec))
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.save({"head": model.head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "config": asdict(cfg)},
                   ckpt_path)
        # small per-epoch snapshot (head + config only) for later analysis of any epoch
        torch.save({"head": model.head.state_dict(), "epoch": epoch, "config": asdict(cfg)},
                   run / f"epoch{epoch:02d}.ckpt")


if __name__ == "__main__":
    main()
