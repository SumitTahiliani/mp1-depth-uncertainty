"""NYUv2 datasets.

Two sources, one class (both store depth as 16-bit PNG in millimetres):
  * labeled : the 1449-frame labeled set converted by prepare_nyuv2.py.
              795 train / 654 test. Depth is IN-PAINTED (no holes).
              The 654 test frames are the Eigen test split -> our val/test set.
  * sync    : the ~24k-frame BTS/AdaBins training split (raw Kinect frames).
              Depth is RAW: holes are stored as 0 and must be masked out.

Each item is a dict:
    image : (3, h, w) float32, ImageNet-normalised (what DINOv2/v3 expect)
    depth : (1, H, W) float32, metres (0 where the sensor had no reading)
    valid : (1, H, W) bool, depth in (min_depth, max_depth) -> use in the LOSS
    eval  : (1, H, W) bool, valid AND Eigen crop             -> use in METRICS
    rgb   : (3, H, W) float32 in [0, 1], un-normalised, for plots

(h, w) == (H, W) unless `image_hw` is set (DINOv2 ablation, see below).

Input size must be a multiple of the backbone patch size:
    DINOv3 (patch 16): 480x640 -> 30x40 = 1200 tokens
    DINOv2 (patch 14): image_hw=(420, 560) -> 30x40 = 1200 tokens
For a fair v2-vs-v3 ablation we match the token count (DINOv3 paper §7.1) by
RESIZING the image only; depth stays at full resolution and the model's output
is upsampled to it.
"""

import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Eigen et al. crop, in full 480x640 coordinates: (top, bottom, left, right).
EIGEN_CROP = (45, 471, 41, 601)
# Raw Kinect RGB has a white/black border with no depth. BTS crops it away for
# training: rows 45:472, cols 43:608 -> 427x565 region we then random-crop from.
RAW_VALID_BOX = (45, 472, 43, 608)


class NYUv2(Dataset):
    def __init__(
        self,
        pairs: list[tuple[Path, Path]],      # (rgb_path, depth_path)
        crop_hw: tuple[int, int] = (480, 640),
        train: bool = False,                 # random crop + h-flip
        pre_crop: tuple[int, int, int, int] | None = None,  # box applied before crop_hw
        image_hw: tuple[int, int] | None = None,  # resize the IMAGE only (DINOv2)
        min_depth: float = 1e-3,
        max_depth: float = 10.0,
    ):
        assert pairs, "empty dataset"
        self.pairs = pairs
        self.crop_hw, self.train, self.pre_crop, self.image_hw = crop_hw, train, pre_crop, image_hw
        self.min_depth, self.max_depth = min_depth, max_depth

        m = np.zeros((480, 640), dtype=bool)
        t, b, l, r = EIGEN_CROP
        m[t:b, l:r] = True
        self.eigen_mask = m

    # ---------- constructors ----------
    @classmethod
    def labeled(cls, root: str | Path, split: str, **kw) -> "NYUv2":
        """root = data/nyuv2 (output of prepare_nyuv2.py), split = 'train' | 'test'."""
        rgb = sorted((Path(root) / split / "rgb").glob("*.png"))
        return cls([(p, p.parent.parent / "depth" / p.name) for p in rgb], **kw)

    @classmethod
    def sync(cls, root: str | Path, filelist: str | Path, **kw) -> "NYUv2":
        """All frames of the BTS list (no split). Training sets use split_sync_scenes()."""
        kw.setdefault("pre_crop", RAW_VALID_BOX)
        return cls(read_sync_pairs(root, filelist), **kw)

    # ---------- item ----------
    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        rgb_p, depth_p = self.pairs[i]
        rgb = np.asarray(Image.open(rgb_p).convert("RGB"), dtype=np.float32) / 255.0
        depth = np.asarray(Image.open(depth_p), dtype=np.float32) / 1000.0  # mm -> m
        eigen = self.eigen_mask

        if self.pre_crop is not None:
            t, b, l, r = self.pre_crop
            rgb, depth, eigen = rgb[t:b, l:r], depth[t:b, l:r], eigen[t:b, l:r]

        # Crop: random during training, centred otherwise.
        H, W = depth.shape
        ch, cw = self.crop_hw
        assert H >= ch and W >= cw, f"crop {self.crop_hw} larger than image {H}x{W}"
        if self.train:
            top, left = np.random.randint(0, H - ch + 1), np.random.randint(0, W - cw + 1)
        else:
            top, left = (H - ch) // 2, (W - cw) // 2
        sl = (slice(top, top + ch), slice(left, left + cw))
        rgb, depth, eigen = rgb[sl], depth[sl], eigen[sl]

        # Horizontal flip is geometry-safe for monocular depth. Vertical flip is
        # NOT: it breaks the floor-at-the-bottom prior the model relies on.
        if self.train and np.random.rand() < 0.5:
            rgb, depth, eigen = rgb[:, ::-1], depth[:, ::-1], eigen[:, ::-1]

        rgb_t = torch.from_numpy(rgb.copy()).permute(2, 0, 1)   # (3,H,W)
        depth_t = torch.from_numpy(depth.copy())[None]          # (1,H,W)
        # depth == 0 (raw holes) fails `> min_depth`, so holes are masked here.
        valid = (depth_t > self.min_depth) & (depth_t < self.max_depth)
        eval_mask = valid & torch.from_numpy(eigen.copy())[None]

        image = (rgb_t - IMAGENET_MEAN) / IMAGENET_STD
        if self.image_hw is not None:
            image = F.interpolate(image[None], size=self.image_hw, mode="bilinear",
                                  align_corners=False)[0]

        return {"image": image, "depth": depth_t, "valid": valid, "eval": eval_mask,
                "rgb": rgb_t, "name": rgb_p.stem}


# ---------------- scene-disjoint split of the BTS training list ----------------

def read_sync_pairs(root: str | Path, filelist: str | Path) -> list[tuple[Path, Path]]:
    """root = folder with the unzipped scene folders (kitchen_0028b/, ...).
    filelist lines: '/kitchen_0028b/rgb_00045.jpg /kitchen_0028b/sync_depth_00045.png 518.8579'
    (3rd column = focal length, unused here)."""
    root = Path(root)
    pairs = []
    for line in Path(filelist).read_text().splitlines():
        parts = line.split()
        if len(parts) < 2 or parts[1] == "None":
            continue
        pairs.append((root / parts[0].lstrip("/"), root / parts[1].lstrip("/")))
    return pairs


def room_id(rgb_path: Path) -> str:
    """'kitchen_0028b' -> 'kitchen_0028'. NYU recorded some rooms in several
    sessions (suffix a/b/c...). They show the SAME room, so they must land on the
    same side of the split, otherwise val leaks training content."""
    return re.sub(r"[a-z]+$", "", rgb_path.parent.name)


def split_sync_scenes(pairs, val_frac: float = 0.1, seed: int = 0,
                      val_max_frames: int = 600, train_eval_frames: int = 300):
    """Hold out whole ROOMS for validation.

    Returns (train_pairs, val_pairs, train_eval_pairs):
      train_pairs      : all frames of the training rooms        -> training
      val_pairs        : <= val_max_frames, evenly subsampled from held-out rooms
                         (consecutive video frames are near-duplicates, so
                         subsampling loses little and keeps eval fast)
      train_eval_pairs : a fixed random subset of train_pairs, scored like val:
                         train-vs-val gap = overfitting; both bad = loss problem
    Deterministic for a given seed, so every run uses the same split.
    """
    rng = random.Random(seed)
    rooms = sorted({room_id(p[0]) for p in pairs})
    rng.shuffle(rooms)
    val_rooms = set(rooms[: max(1, round(val_frac * len(rooms)))])

    train = [p for p in pairs if room_id(p[0]) not in val_rooms]
    val_all = [p for p in pairs if room_id(p[0]) in val_rooms]
    step = max(1, len(val_all) // val_max_frames)
    val = val_all[::step][:val_max_frames]
    train_eval = rng.sample(train, min(train_eval_frames, len(train)))
    return train, val, train_eval
