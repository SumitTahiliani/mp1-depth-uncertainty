"""Live depth + uncertainty from a laptop webcam: a tape-measure sanity check of the NYU model.

    uv add opencv-python                     # once
    uv run python scripts/webcam_depth.py --fx 500          # q to quit, s to save a frame

Why this is a FAIR test (unlike the robot): a webcam at desk/hand height (~0.7-1.2 m) in an
indoor room is close to NYU's own setup, so depth should be roughly right without any fix.
Only the focal length differs, corrected with x f/518.9 (DECISIONS #12).

Your webcam's focal length (fx, pixels at 640x480): if unknown, MEASURE it once:
    hold an object of known width W (e.g. an A4 sheet, 0.297 m long side) at a measured
    distance Z (e.g. 1.0 m), read its width w in pixels from the window (it prints the
    pixel coordinate under the crosshair), then fx = w * Z / W.
    Typical laptop webcams: ~450-550 px.  Wrong fx -> depth off by the same factor.

Window: rgb | depth (0-5 m, near = bright) | sigma. The centre crosshair prints
depth ± sigma: stand a tape-measured 1 / 2 / 3 m from a wall or door and compare.
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from mp1.ensemble import EnsembleModel
from mp1.sim_infer import predict

CKPTS = ["checkpoints/bnll_s0.ckpt", "checkpoints/bnll_s1.ckpt", "checkpoints/bnll_s2.ckpt"]


def colour(x, vmax, cmap):
    x = np.clip(np.nan_to_num(x) / vmax, 0, 1)
    return cv2.applyColorMap((255 * x).astype(np.uint8), cmap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0, help="/dev/video<N>")
    ap.add_argument("--fx", type=float, default=500.0, help="webcam focal length in px at 640x480")
    ap.add_argument("--ckpts", nargs="+", default=CKPTS)
    ap.add_argument("--temperature", type=float, default=2.04)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EnsembleModel(a.ckpts).to(dev).eval()
    cap = cv2.VideoCapture(a.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    out_dir = Path("outputs/webcam")
    n_saved, last_print = 0, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            print(f"no frame from /dev/video{a.cam}: try --cam 1/2/3")
            break
        bgr = cv2.resize(bgr, (640, 480))
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        # mode "scale" at 640x480: input stays 640x480, depth x fx/518.86
        mu, va, ve, _, factor = predict(model, rgb, a.fx, "scale", dev)
        depth = np.exp(mu)
        sigma = a.temperature * np.sqrt(va + ve)
        h, w = depth.shape
        cy, cx = h // 2, w // 2
        dc = float(np.median(depth[cy - 5:cy + 6, cx - 5:cx + 6]))
        sc = float(np.median(sigma[cy - 5:cy + 6, cx - 5:cx + 6]))
        lo, hi = dc * math.exp(-sc), dc * math.exp(sc)

        view = np.hstack([bgr, colour(5.0 - depth, 5.0, cv2.COLORMAP_INFERNO),
                          colour(sigma, 1.0, cv2.COLORMAP_MAGMA)])
        for off in (0, w, 2 * w):
            cv2.drawMarker(view, (cx + off, cy), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.putText(view, f"centre {dc:.2f} m  (1-sigma {lo:.2f}-{hi:.2f})  fx={a.fx:.0f} factor {factor:.3f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("webcam depth | sigma   (q quit, s save)", view)
        if time.time() - last_print > 1.0:
            print(f"centre depth {dc:.2f} m ± {100 * (math.exp(sc) - 1):.0f}%")
            last_print = time.time()
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            out_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / f"webcam_{n_saved:02d}.png"), view)
            print("saved", out_dir / f"webcam_{n_saved:02d}.png")
            n_saved += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
