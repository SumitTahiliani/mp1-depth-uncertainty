# MP1 design decisions

One entry per choice: **what** → **why** → **alternative** → **evidence** → **likely follow-up**.
"TBD" = evidence still to come from a run. Numbers are filled in only from logged runs.

---

## 1. Backbone: frozen DINOv3 (ViT-B/16 main, ViT-S/16 for development)
- **Why:** the project question is how far *frozen* foundation features go for robot perception. Frozen also means: only a 10.6M-param head trains (8 min/epoch on an L4), a 3-model ensemble is cheap (the backbone is shared), and the backbone's generality is intact for zero-shot tests (ClearGrasp, Gazebo).
- **Alternative:** fine-tune the backbone (Depth Anything V2 style). It gives better NYU numbers, but costs much more compute, risks overfitting 24k frames, and gives up the shared-backbone story.
- **Evidence:** published frozen-backbone reference points: DINOv2 ViT-B/14 + DPT, RMSE 0.317 (DINOv2 paper, Table 11); DINOv3 ViT-B linear probe, RMSE 0.373 (DINOv3, Table 14). The protocols differ from ours; list them in the README. Ours: TBD.
- **Follow-up:** "When would you unfreeze?" Once frozen features plateau on a domain far from LVD-1689M (e.g. a robot's wrist camera), by partial fine-tuning (last blocks or LoRA) at a 10× lower LR than the head.

## 2. Taps: blocks 3/6/9/12 (HF `hidden_states[3, 6, 9, 12]`)
- **Why:** evenly spaced depths give a mix of low-level (edges) and high-level (layout, semantics) features, as in DPT. DINOv3's own analysis shows geometric tasks peak at intermediate, not final, layers.
- **Alternative:** only the last layer (linear-probe style): it loses fine detail and edges blur.
- **Evidence:** TBD (no tap ablation planned; cite DPT and DINOv3).
- **Follow-up:** "Why drop 5 tokens?" CLS + 4 registers carry no spatial position; only the 1200 patch tokens reshape to a 30×40 grid.

## 3. Normalization: final LayerNorm on the last tap only, plus a trainable BatchNorm on all 4 taps in the head
- **Why:** intermediate DINOv3 layers have a few huge-valued channels. BatchNorm normalizes each channel separately (column-wise), so the outliers can't dominate. LayerNorm normalizes each token across channels (row-wise), so one huge channel squashes the rest. The last layer keeps the LayerNorm the model was trained with (DINOv3 App. D.11).
- **Alternative:** final LayerNorm on all taps (the ablation flag `--final-norm-on all`).
- **Evidence:** raw feature std at taps 3/6/9 = 0.87 / 1.37 / 3.04 vs 0.38 at tap 12 after LayerNorm (exit-check run). Ablation: TBD (in the cut list, item 3).
- **Follow-up:** "BatchNorm at batch 8, is that a problem?" Statistics pool over 8 × 26 × 34 spatial positions per channel, so they're stable. At eval, the running averages are used.

## 4. Head: DPT-lite with Depth Anything V2 widths (ViT-B: features 128, out_channels [96, 192, 384, 768])
- **Why:** a ViT has a single 1/16 resolution, while dense depth needs both global layout and sharp edges. Reassemble builds a fake CNN pyramid (1/4, 1/8, 1/16, 1/32); fusion merges it coarse to fine, like a U-Net decoder. The widths are proven ones (DAv2), so no width search was needed.
- **Alternatives:** a linear probe (blurry, no multi-scale); a single-scale conv upsampler (loses the early-layer detail); a full DPT (more parameters for little gain on a frozen backbone).
- **Evidence:** 10,601,314 trainable params (unit-tested). Result: TBD.
- **Follow-up:** "Why a transposed conv in Reassemble but bilinear in fusion?" Kernel = stride gives a learned, non-overlapping upsample with no checkerboard artifacts. Fusion only needs a cheap ×2, and its RCUs do the learning.

## 5. Output parameterization: μ = log-depth, s = log-variance; no final activation; bias initialised to log 2.5 m
- **Why:** log-depth makes errors relative (10 cm matters at 1 m, not at 8 m). Predicting s (rather than σ) keeps the variance positive with no constraint and no division by zero. The bias init starts the model at the NYU mean depth with unit variance.
- **Alternative:** predict depth and σ directly with a softplus. Then errors at far range dominate the loss, and σ can approach 0, making the loss unstable.
- **Follow-up:** "Why is your NLL negative?" Constants are dropped, and s < 0 (confident predictions) makes the `+s` term negative.

## 6. Loss: Gaussian NLL vs SILog vs β-NLL
- **Why NLL:** it learns per-pixel aleatoric uncertainty with no uncertainty labels; the optimum is σ² = squared error.
- **Why SILog as the baseline:** it's the standard NYU loss (BTS/AdaBins), with λ = 0.85 so most of it is scale-invariant. We use the square root but not ×10, since a constant factor makes no real difference with Adam.
- **Problem found:** plain NLL "gives up". The μ-gradient is r/σ², so high-σ pixels (far range) stop learning, and the model lowers its loss through confidence, not accuracy.
- **Evidence (old split, test set used only for monitoring, so not reportable):** NLL test AbsRel 0.126 → 0.139 → 0.185 over epochs 0–2 while train NLL fell (−0.93 → −1.45). A SILog control, identical except for the loss, improved 0.115 → 0.102 (train 0.113 → 0.093). So the loss is the cause, not the pipeline. Final val table (SILog / NLL / β-NLL / μ-warmup): TBD. **SILog on val (held-out rooms), run `vitb_silog_l4_new`, 8 epochs.** Val AbsRel by epoch: 0.122 / 0.116 / 0.123 / 0.119 / 0.119 / 0.106 / 0.103 / **0.109**. **Reported (last epoch): AbsRel 0.109, RMSE 0.400, δ1 0.905.** Train-eval at the last epoch: AbsRel 0.071, δ1 0.984.
  - *Correction to the earlier "overfitting plateau" reading:* val was flat at about 0.12 while the LR was high (1.9e-4 → 6e-5). It only improved once the cosine schedule took the LR below 3e-5 (epoch 5). So don't judge a run before the LR decays, and report the last epoch.
  - The real generalisation gap is between rooms the model saw and new rooms: 0.071 vs 0.109.
  - Epoch-to-epoch noise of about ±0.006 remains even at tiny LR. A likely cause is the head's BatchNorm running statistics, which keep updating whatever the LR is. Next step: check it by re-evaluating epoch 6 vs epoch 7.
  - The worst bin is 0–2 m (last-epoch AbsRel 0.141 vs 0.088 at 2–4 m), the range that matters for collisions.
- **Plain NLL on val, run `vitb_nll`, 8 epochs.** Val AbsRel by epoch: 0.119 / 0.153 / 0.126 / 0.112 / 0.137 / 0.107 / 0.112 / **0.117**. **Reported (last epoch): AbsRel 0.117, RMSE 0.425, δ1 0.888.** That is about 7% worse than SILog, and much noisier.
  - Val NLL by epoch: −1.41 / −1.22 / −1.37 / −1.19 / −0.47 / −1.01 / −0.58 / **−0.10**, while the training loss kept falling (−0.92 → −2.17). The uncertainty overfits.
  - **The predictions are overconfident.** Val s reached −5.3 to −6.0, so σ = e^{s/2} ≈ 0.05–0.07 in log-depth. That claims errors of about 5–7%, while the actual AbsRel is about 11%. The expected temperature is T ≈ 2–3, which `fit_temperature` should confirm.
  - The ranking looks partly right: the 0–2 m bin has the highest σ, and it is also the worst-error bin. AUSE will measure this properly.
  - On the val split the μ degradation is milder than on the old split (0.117, not 0.185). The pathology shows up mainly as overconfidence, not as μ collapsing.
- **β-NLL on val, run `vitb_bnll` (β = 0.5), 8 epochs.** Val AbsRel by epoch: 0.129 / 0.132 / 0.163 / 0.111 / 0.133 / 0.111 / 0.108 / **0.114**. **Reported (last epoch): AbsRel 0.114, RMSE 0.417, δ1 0.897, val NLL −0.21.** σ is still overconfident (s ≈ −5.4 to −6.0).
- **Val table (last epoch, one seed each):**

  | loss | AbsRel | RMSE | δ1 | val NLL |
  |---|---|---|---|---|
  | SILog | 0.109 | 0.400 | 0.905 | (no σ trained) |
  | NLL | 0.117 | 0.425 | 0.888 | −0.10 |
  | β-NLL 0.5 | 0.114 | 0.417 | 0.897 | −0.21 |

  - **The differences between losses are smaller than the epoch-to-epoch noise** (±0.006, with spikes up to +0.05 within a run).
  - **All three runs got worse from epoch 6 to epoch 7 at an almost-zero LR** (0.103 → 0.109, 0.112 → 0.117, 0.108 → 0.114). NLL and β-NLL both spiked at epoch 4 with the same val NLL (−0.47 vs −0.48). The three runs share a seed, so they see the same batch order. This points to the head's BatchNorm running statistics (the BN on the Reassemble inputs), not to the loss.
  - **Test without retraining:** `evaluate --precise-bn 200` recomputes the BN statistics as a plain average over 200 training batches. If epochs 6 and 7 agree once that's done, the BN hypothesis is confirmed.
  - **Decision:** use β-NLL for the uncertainty model. It's the better of the two σ-learning losses on both AbsRel and NLL, and it has a known reason to help (the β weight). SILog stays as the accuracy baseline. Seed variance comes from the 3-seed ensemble. The μ-warmup run is skipped, because one more single-seed run can't be resolved against this noise.
- **Alternatives / fixes:** β-NLL (β = 0.5; the detached σ^(2β) weight cancels part of 1/σ²); a μ-first warmup (SILog for epoch 0, then NLL); a detached-mean NLL (SILog trains μ, NLL trains s only).
- **Follow-up:** "Why detach the β weight?" Otherwise the model could lower the loss by changing s *through the weight*, defeating its purpose.

## 7. Data: BTS/AdaBins raw split (24,231 frames), depth holes masked out
- **Why:** the 795 labeled frames are too few for a 10M-param head. Raw frames have sensor holes (depth = 0). Masking them, rather than in-painting, trains only on real measurements.
- **Alternative:** the in-painted labeled set only. Ablation: 795 vs 24k frames, TBD.
- **Follow-up:** "Why mask before taking the log?" log(0) = −inf, and −inf × 0 = NaN, which would poison the gradients even for masked pixels.

## 8. Validation: a scene-disjoint split (10% of ROOMS held out); test is used only for final tables
- **Why:** consecutive video frames are near-duplicates, so a random-frame split would leak. NYU recorded some rooms in several sessions (kitchen_0028a/b), so the split is by *room*. Tuning on the 654 test frames would inflate the reported numbers.
- **Alternative:** using test for monitoring (what the first runs did; those numbers are not reported).
- **Evidence:** unit-tested to be room-disjoint and deterministic (`tests/test_split.py`). Val = ≤600 frames subsampled evenly from held-out rooms. Train-eval = 300 fixed training frames, scored identically, to separate overfitting from loss problems.
- **Follow-up:** "How do you know val is representative of test?" Both are held-out NYU rooms; compare their per-depth-bin pixel fractions (`frac_*` in the logs).

## 9. Augmentation: pre-crop to the Kinect-valid box, random 416×544 crop, horizontal flip only
- **Why:** the border has no depth. Random crops prevent memorising pixel positions, and 416 and 544 are multiples of 16. A horizontal flip is geometrically safe; a vertical flip breaks the floor-at-the-bottom prior.
- **Alternative:** colour jitter or scale augmentation. Scale changes would alter apparent metric depth, which is wrong for metric depth unless depth is rescaled to match.
- **Follow-up:** "Would the flip be safe if you used intrinsics?" Only if the principal point is mirrored too.

## 10. Eval protocol: full frame, exp(μ) clipped to [1e-3, 10] m, Eigen crop, per-image mean, last epoch
- **Why:** this matches the standard NYU protocol, so numbers are comparable. Per-image averaging weights every scene equally. Reporting the last epoch avoids choosing a model by its test score.
- **Plus:** per-depth-bin pooled AbsRel/RMSE and mean s (0–2, 2–4, 4–6, 6–10 m) show *where* errors and uncertainty sit, which is how we detect "giving up" at far range.
- **Follow-up:** "Per-image vs pooled AbsRel?" They can differ noticeably; state which one you use.

## 11. Optimization: AdamW, lr 2e-4, wd 1e-2, batch 8, 500-step warmup + cosine, grad clip 1.0, bf16 (fp16 + GradScaler on T4)
- **Why:** warmup protects the early steps, while Adam's moment estimates and BatchNorm's statistics are still noisy. Cosine decay settles the model at the end. Clipping caps NLL's gradient spikes (the 1/σ² factor). bf16 has fp32's range, so no scaler is needed; fp16 underflows small gradients without loss scaling. Losses are computed in fp32.
- **Evidence:** about 6.6 it/s on an L4, about 8 min/epoch, 8 epochs within the 3 h cap. Checkpoints save the optimizer and scheduler state, so a resumed run is identical.
- **Follow-up:** "Why save the optimizer state?" Adam's m and v set each parameter's step size. Without them, every parameter takes a full-LR step right after resuming.

## 12. Sim deployment: focal normalisation for the Gazebo camera
- **Why:** monocular metric depth is learned for NYU's focal length (518.9 px at 640×480). An object of height H at depth Z spans f·H/Z pixels, so a camera with a smaller f makes objects look smaller, and the model reads that as *farther away*.
- **Numbers:** the TB4 sim camera is 320×240 with fx = 221.8 px (HFOV ≈ 71.6° vs NYU's ≈ 63.3°). Upsampled to 640×480, f = 443.5 px, so depth_true ≈ depth_pred × 443.5 / 518.9 = depth_pred × **0.855**. Without it, every obstacle reads about 17% too far away, which is the unsafe direction.
- **Alternative:** median scaling against sensor depth. That needs ground-truth depth at runtime, so it's only usable for evaluation.
- **Evidence:** TBD (sim AbsRel with vs without the factor).
- **Follow-up:** "What else breaks the transfer?" Rendering vs real-image appearance, a different camera height and pitch, and lens distortion (zero in the sim).
