# MP1: Monocular depth with uncertainty on frozen DINOv3

**Result:** _TBD — one line with the headline numbers._

## Setup
```bash
uv sync
uv run hf auth login                 # DINOv3 weights are gated
bash scripts/download_nyuv2.sh       # ~2.8 GB
uv run python -m mp1.prepare_nyuv2   # .mat -> PNGs in data/nyuv2
uv run python scripts/check_features.py
uv run pytest                        # hand-coded head, losses, metrics
```
Training data: the ~24k-frame BTS/AdaBins NYUv2 split (`scripts/download_nyuv2_sync.sh`); training runs on Colab via `colab/train_mp1.ipynb`.

**Eval protocol:** NYUv2 Eigen test (654 images). The prediction is upsampled to GT resolution, depth = exp(μ) clipped to [1e-3, 10] m. Metrics are computed on valid pixels inside the Eigen crop, per image, then averaged over images. The last epoch is reported (no checkpoint selection on test).

## Metrics (NYUv2 Eigen test, 654 images)
| Model | AbsRel ↓ | RMSE ↓ | δ1 ↑ | NLL ↓ | AUSE ↓ |
| --- | --- | --- | --- | --- | --- |
| _TBD_ | | | | | |

## Ablation: DINOv2 vs DINOv3
_TBD_

## Uncertainty and failure analysis
_TBD: sparsification curve, calibration plot, errors by region, 10 worst images, ClearGrasp/DROID zero-shot._

## What I'd do next
_TBD_
