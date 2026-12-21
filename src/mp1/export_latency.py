"""Latency of the depth model on THIS GPU, and an ONNX export of the ensemble.

    uv add onnx onnxscript onnxruntime-gpu          # once
    uv run python -m mp1.export_latency --ckpts checkpoints/bnll_s0.ckpt \
        checkpoints/bnll_s1.ckpt checkpoints/bnll_s2.ckpt --onnx checkpoints/ensemble.onnx

What it measures (batch 1, 640x480 input = what the sim node will send):
  1. PyTorch eager, fp32 and bf16/fp16 autocast:
       backbone alone | one head | full ensemble (backbone once + K heads)
     -> shows where the time goes. Expect the frozen ViT-B (86M) to dominate and each
        10.6M head to be cheap, which is WHY the shared-backbone ensemble is affordable.
  2. ONNX export of the full ensemble (outputs mu, var_ale, var_epi), then
     ONNX Runtime with the CUDA provider: latency + max |diff| vs PyTorch (sanity).
Timing: 10 warm-up runs, then median of 50, with torch.cuda.synchronize() around
each call (GPU work is asynchronous; without sync you time only the launch).
READ CAREFULLY: why warm-up and synchronize matter -- the usual interview trap.
"""

import argparse
import statistics
import time

import numpy as np
import torch
from torch import nn

from mp1.ensemble import EnsembleModel

H, W = 480, 640


def bench(fn, n_warm=10, n=50) -> float:
    """Median wall time of fn() in ms, GPU-synchronised."""
    for _ in range(n_warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


class Exportable(nn.Module):
    """Plain-tensor outputs for ONNX: mu, var_ale, var_epi, each (1,1,H,W)."""

    def __init__(self, ens: EnsembleModel):
        super().__init__()
        self.ens = ens

    def forward(self, x):
        return self.ens.forward_parts(x)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--onnx", default=None, help="write the ensemble ONNX here (skip if omitted)")
    args = ap.parse_args()
    assert torch.cuda.is_available(), "needs the GPU"
    dev = "cuda"

    ens = EnsembleModel(args.ckpts).to(dev).eval()
    x = torch.randn(1, 3, H, W, device=dev)
    half = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    feats = ens.backbone(x)

    rows = []
    for label, dtype in (("fp32", None), (str(half).split(".")[-1], half)):
        ctx = (lambda: torch.autocast(dev, dtype=dtype)) if dtype else torch.no_grad
        def run(f):
            def g():
                with ctx():
                    f()
            return g
        rows.append((label,
                     bench(run(lambda: ens.backbone(x))),
                     bench(run(lambda: ens.heads[0](feats, out_hw=(H, W)))),
                     bench(run(lambda: ens.forward_parts(x)))))
    print(f"\nPyTorch eager, batch 1, {W}x{H}, {torch.cuda.get_device_name()}")
    print(f"  {'precision':10s} {'backbone':>10s} {'1 head':>10s} {f'ensemble K={len(ens.heads)}':>14s}")
    for label, b, h, e in rows:
        print(f"  {label:10s} {b:8.1f}ms {h:8.1f}ms {e:12.1f}ms   (~{1000 / e:.0f} Hz)")

    if not args.onnx:
        return
    import onnxruntime as ort
    model = Exportable(ens).eval()
    torch.onnx.export(model, (x,), args.onnx, input_names=["image"],
                      output_names=["mu", "var_ale", "var_epi"], opset_version=18, dynamo=True)
    print(f"\nexported {args.onnx}")
    # ORT's CUDA provider dlopen()s CUDA libs (cuRAND, cuBLAS, cuDNN) itself. They live in the
    # pip nvidia-* wheels, not on LD_LIBRARY_PATH; preload_dlls() loads them from site-packages.
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    sess = ort.InferenceSession(args.onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("  ORT providers:", sess.get_providers())
    if "CUDAExecutionProvider" not in sess.get_providers():
        print("  WARNING: ORT fell back to CPU -- its latency below is NOT a GPU number")
    xn = x.cpu().numpy()
    outs = sess.run(None, {"image": xn})
    ref = [t.float().cpu().numpy() for t in model(x)]
    print("  max |ORT - torch| (mu, var_ale, var_epi):",
          ", ".join(f"{np.abs(a - b).max():.2e}" for a, b in zip(outs, ref)))
    for _ in range(10):
        sess.run(None, {"image": xn})
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {"image": xn})            # ORT run() is synchronous
        ts.append((time.perf_counter() - t0) * 1000)
    e = statistics.median(ts)
    print(f"  ORT fp32 ensemble: {e:.1f} ms (~{1000 / e:.0f} Hz), includes host<->device copies")


if __name__ == "__main__":
    main()
