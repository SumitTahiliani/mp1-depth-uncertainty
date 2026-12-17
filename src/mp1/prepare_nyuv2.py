"""One-time conversion: NYUv2 labeled .mat -> plain PNG files.

Output layout:
    <out>/{train,test}/rgb/00001.png     8-bit RGB, 480x640
    <out>/{train,test}/depth/00001.png   16-bit PNG, depth in millimetres

Why convert: the .mat is one 2.8 GB HDF5 file. PNGs are easy to inspect, copy to
Colab/Drive, and read from multiple DataLoader workers.

READ CAREFULLY:
  * MATLAB stores arrays column-major, so h5py sees them transposed:
      images: (N, 3, W=640, H=480) -> we transpose each to (H, W, 3)
      depths: (N, W=640, H=480)    -> transpose to (H, W)
  * `depths` are the *in-painted* (hole-filled) maps. This is what the Eigen
    test protocol evaluates against. `rawDepths` (with holes) is not used.
  * splits.mat indices are 1-based (MATLAB).

Usage:
    uv run python -m mp1.prepare_nyuv2 --raw data/raw --out data/nyuv2
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import scipy.io
from PIL import Image
from tqdm import tqdm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/nyuv2"))
    ap.add_argument("--scenes-only", action="store_true",
                    help="only write splits/nyuv2_labeled_scenes.txt (frame id -> scene)")
    args = ap.parse_args()

    if args.scenes_only:
        write_scene_names(args.raw / "nyu_depth_v2_labeled.mat", Path("splits/nyuv2_labeled_scenes.txt"))
        return

    splits = scipy.io.loadmat(args.raw / "splits.mat")
    split_idx = {
        "train": splits["trainNdxs"].ravel() - 1,  # 1-based -> 0-based
        "test": splits["testNdxs"].ravel() - 1,
    }
    assert len(split_idx["train"]) == 795 and len(split_idx["test"]) == 654

    with h5py.File(args.raw / "nyu_depth_v2_labeled.mat", "r") as f:
        images, depths = f["images"], f["depths"]  # lazy: read one frame at a time
        for split, idxs in split_idx.items():
            (args.out / split / "rgb").mkdir(parents=True, exist_ok=True)
            (args.out / split / "depth").mkdir(parents=True, exist_ok=True)
            for i in tqdm(idxs, desc=split):
                rgb = images[i].transpose(2, 1, 0)  # (3,W,H) -> (H,W,3), uint8
                d_m = depths[i].T                   # (W,H) -> (H,W), float32 metres
                d_mm = np.clip(d_m * 1000.0, 0, 65535).astype(np.uint16)
                name = f"{i + 1:05d}.png"           # keep the original 1-based id
                Image.fromarray(rgb).save(args.out / split / "rgb" / name)
                Image.fromarray(d_mm).save(args.out / split / "depth" / name)

    print("done:", {s: len(v) for s, v in split_idx.items()})


def write_scene_names(mat_path: Path, out: Path) -> None:
    """The labeled set's 'scenes' field (e.g. 'kitchen_0028b') per frame, so the
    795-frame ablation can drop frames from rooms held out for validation.
    MATLAB cell arrays of strings arrive in h5py as object references to uint16 char arrays."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(mat_path, "r") as f:
        refs = f["scenes"][0]
        names = ["".join(chr(c) for c in f[r][:].ravel()) for r in refs]
    out.write_text("".join(f"{i + 1:05d} {n}\n" for i, n in enumerate(names)))
    print(f"wrote {len(names)} scene names to {out}; first: {names[0]}")


if __name__ == "__main__":
    main()
