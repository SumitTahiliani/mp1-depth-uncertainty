# MP1: Monocular metric depth with calibrated uncertainty, from NYUv2 to a Gazebo robot

A frozen **DINOv3 ViT-B/16** with a small trained **DPT-style head** predicts per-pixel log-depth **and** its uncertainty. A 3-member deep ensemble is calibrated with one temperature, then run on a simulated TurtleBot 4 (ROS 2 Jazzy, Gazebo Harmonic, Nav2) to feed an uncertainty-aware costmap.

**Results in one paragraph:**
- On NYUv2 test the ensemble reaches **AbsRel 0.105**, and its **±2σ intervals cover 95.8%** of errors (target 95.4%), using a temperature fitted only on validation. It runs at **38 ms/frame (26 Hz)** in bf16 on a laptop RTX 4060.
- On the robot, the camera sits **0.24 m** above the floor instead of NYU's ~1.2 m, and depth came out **2.8× too far**. Floor geometry recovered the scale (sim AbsRel 1.60 → 0.23), but phantom obstacles remained, and network-only navigation got stuck.
- **Fine-tuning only the head on 1,350 teleport-collected sim frames** (with NYU replay) gave these results on a **held-out world**:
  - AbsRel **0.446 → 0.261**
  - phantom obstacles **26–30% → 1–2%**
  - the robot **navigates past the obstacles** using network depth alone (LiDAR removed from the costmap)
- See [DECISIONS.md](DECISIONS.md) for every design decision with evidence.

## Model
| piece | choice |
|---|---|
| backbone | DINOv3 ViT-B/16, **frozen**; taps at blocks 3/6/9/12 |
| head | DPT-lite: reassemble (4 scales) → RefineNet-style fusion → 2 output channels; 10.6M trainable parameters |
| outputs | μ = log-depth, s = log-variance (σ = e^{s/2}) |
| loss | β-NLL (β = 0.5) on log-depth; SILog and plain Gaussian NLL compared (DECISIONS #6) |
| data | NYUv2, the BTS 24k raw split minus validation rooms (22,115 frames); val = 10% of rooms, scene-disjoint |
| training | 8 epochs, AdamW 2e-4, cosine schedule, bf16, Colab L4 (~7 min/epoch) |
| ensemble | 3 seeds sharing one backbone run; mixture variance = mean σ_k² + var μ_k |
| calibration | one temperature T = 2.04 on σ, fitted on val, reused unchanged on test |

## NYUv2 results
**Validation, per-image mean, last epoch** (seed spread 0.113 ± 0.001 AbsRel):

| model | AbsRel ↓ | RMSE ↓ | δ1 ↑ |
|---|---|---|---|
| SILog (no σ) | 0.109 | 0.400 | 0.905 |
| Gaussian NLL | 0.117 | 0.425 | 0.888 |
| β-NLL, single seed | 0.113 | 0.415 | 0.899 |
| **β-NLL, 3-ensemble** | **0.110** | **0.402** | **0.905** |

**Test: uncertainty** (654 Eigen frames, pooled over 2,000 px per image; T taken from val):

| test | AbsRel | NLL ↓ | AUSE ↓ | ±1σ cov (0.683) | ±2σ cov (0.954) |
|---|---|---|---|---|---|
| single | 0.1085 | −1.54 | 0.0399 | 0.723 | 0.955 |
| **3-ensemble** | **0.1051** | **−1.58** | **0.0375** | 0.728 | 0.958 |

![sparsification and calibration, test](docs/figures/uncertainty_test.png)

**What the numbers say:**
- **Calibration transfers from val to test.**
- **Heavy tails:** ±1σ is over-covered, because heavy-tailed residuals inflate T.
- **Epistemic σ adds no ranking value:** aleatoric-only AUSE is 0.0376, essentially the same. That's expected when all members share a frozen backbone.
- **The near range (0–2 m), the one that matters for collisions, is well calibrated** (coverage 0.69 / 0.70).

**Latency** (RTX 4060 Laptop, batch 1, 640×480; warm-up + `cuda.synchronize`):

| | backbone | one head | 3-ensemble |
|---|---|---|---|
| PyTorch bf16 | 16.7 ms | 7.2 ms | **38.2 ms (26 Hz)** |
| ONNX Runtime CUDA, fp32 | | | 73.5 ms |

Because the backbone is shared, uncertainty costs **+60% compute instead of +200%**.

## Sim: from NYU to a 0.24 m robot camera
Frames were captured from the TB4's RGB-D camera, with a thin dark pole at 0.64, 1.04 and 3.04 m. Sim depth is used **only to grade**.

| correction | what it fixes | scene AbsRel | pred / true |
|---|---|---|---|
| none | — | (worse, not logged) | 3.26 |
| ×0.855 focal normalisation | f = 443.6 vs NYU 518.9 | 1.60 | 2.79 |
| **floor scale** (1 parameter) | camera height: Z_floor = f·h / (v − c_y), median ratio | **0.225** | 0.98 |
| floor fit (2 params, log-linear) | far-range compression (slope b ≈ 2.1) | 0.150 | 0.97 |

![pole at 1 m after floor scaling: rgb, GT, prediction, |error|, sigma, z](docs/figures/pole_1m_floor.png)

**Findings:**
- **Monocular "metric" depth is learned priors** (object sizes, focal length, camera height). Each prior that changes needs its own correction.
- **The 1-parameter floor scale is exact up close** (the 1 m pole reads 1.04 m) but squashes far walls to about 1.5 m.
- **The 2-parameter fit un-squashes the far range** (far phantoms 13–34% → 0–2%) but doubles near-range error.
- **Thin objects are compressed hardest.** The pole reads 0.89 / 1.04 / 1.53 m for true 0.64 / 1.04 / 3.04 m, but σ marks it as the most uncertain pixel in the frame.
- **σ does *not* flag phantoms** from the domain shift (12–14% of phantoms have σ above p90, vs 10% by chance). It learned NYU's noise, not "I'm on a different robot".

## Sim fine-tune: closing the viewpoint gap (DECISIONS #19)
- **Data:** `sim/collect_dataset.py` teleports the TB4 to random level poses (no driving): 1,500 frames from the **depot** world for training, 200 from the **warehouse** world as a held-out test.
- **Training:** `mp1.finetune_sim` trains each of the 3 heads from its NYU checkpoint (backbone frozen, β-NLL, 4 epochs). Each step mixes one sim batch with one NYU replay batch, against catastrophic forgetting.

| warehouse (never seen) | AbsRel | δ1 | floor scale s | far phantoms | floor phantoms |
|---|---|---|---|---|---|
| NYU heads + focal + floor scale | 0.446 | 0.35 | 0.46 | 26.2% | 29.8% |
| **sim-fine-tuned heads, raw** | **0.261** | **0.60** | **0.95** | **1.3%** | **1.9%** |

- **Depot val:** 0.085 AbsRel, and σ is calibrated with T = 1.22 (±1σ / ±2σ = 0.681 / 0.954).
- **Generalisation gap:** depot 0.09 vs warehouse 0.26, and the warehouse needs T ≈ 3. One building is not enough variety.

## Closed loop (Nav2, LiDAR removed from all costmaps)

| depth source | costmap | result |
|---|---|---|
| NYU heads + geometry fixes | plain (mark + clear) | stuck: phantoms surround the robot |
| NYU heads + geometry fixes | uncertainty rule v0 (mark-only for uncertain) | stuck: phantoms accumulate |
| **sim-fine-tuned heads** | plain | **reached the goal** (4 m in 8.6 s), also with randomly dropped obstacles |
| sim-fine-tuned heads | uncertainty-aware rule (near edge + mark-only) | **TODO**: the with-vs-without-uncertainty comparison |

- **Remaining risk:** only 36–54% of real obstacle pixels get marked at a 1.5 m cap. Obstacles near the cap read too far.
- **Planned rule:** place uncertain obstacles at the near edge z·e^(−σ), and never let them clear.

## Reproduce
```bash
uv sync && uv run hf auth login                  # DINOv3 weights are gated
bash scripts/download_nyuv2_sync.sh && uv run python -m mp1.prepare_nyuv2
uv run pytest                                    # head, losses, metrics, split, uncertainty, scale recovery, costmap rule
# train: colab/train_mp1.ipynb (L4); evaluate:
uv run python -m mp1.ensemble --ckpts checkpoints/bnll_s{0,1,2}.ckpt --split test --dump outputs/ens_test.npz
uv run python -m mp1.uncertainty_report ...      # see DECISIONS #14
uv run python -m mp1.export_latency --ckpts checkpoints/bnll_s{0,1,2}.ckpt --onnx checkpoints/ensemble.onnx
# sim (ROS 2 Jazzy + Gazebo Harmonic): sim/capture_frame.py -> mp1.sim_infer --focal floor floorfit
# closed loop: sim/make_nav2_params.py, sim/depth_costmap_node.py, sim/run_trial.py (see their docstrings)
```

## Layout
`src/mp1/`:
- **model:** `head.py`, `losses.py`, `metrics.py`, `uncertainty.py`
- **sim calibration:** `scale_recovery.py`
- **costmap:** `costmap_rule.py`
- **pipeline:** `data.py`, `backbone.py`, `model.py`, `train.py`, `evaluate.py`, `ensemble.py`, `uncertainty_report.py`, `sim_infer.py`, `export_latency.py`

`sim/`: ROS 2 nodes, Nav2 params, obstacle models. `tests/`: unit tests with hand-checkable numbers.

## Not done / next
- Uncertainty-aware costmap rule + with-vs-without table; more sim worlds for the generalisation gap
- Camera + LiDAR fusion costmap; time-decayed marking
- DINOv2 vs DINOv3 ablation; ClearGrasp (transparent objects) zero-shot
- Laplace likelihood or coverage-matched T for the heavy tails
