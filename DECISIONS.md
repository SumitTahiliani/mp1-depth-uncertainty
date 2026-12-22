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
  - **Test without retraining:** `evaluate --precise-bn 200` recomputes the BN statistics as a plain average over 200 training batches. Result on `vitb_silog`:

    | ckpt | EMA BN (as trained) | precise BN |
    |---|---|---|
    | epoch 6 | 0.1032 | 0.1116 |
    | epoch 7 | 0.1091 | 0.1066 |

    - **The hypothesis is only partly confirmed.** Re-estimating the BN statistics alone, with no weight change, moves AbsRel by 0.003–0.008, which is as big as the gap between epochs. So BN statistics are a real noise source.
    - Precise BN didn't make the two epochs agree, though, and it isn't better in general (epoch 6 got worse).
    - **Conclusion:** a single-run, single-epoch val AbsRel has noise of about ±0.006. The loss differences in the table (0.109 / 0.114 / 0.117) are at that level, so they're not significant from one seed.
  - **Kept:** EMA BN statistics and the last-epoch protocol, so every run is evaluated the same way. Error bars come from 3 seeds.
  - **Follow-up / alternative:** replace the BN in Reassemble with a batch-independent norm (LayerNorm or GroupNorm over channels). That would still tame DINO's outlier channels, but there would be no running statistics, so evaluation would behave exactly like training. Not done: it would mean re-running the whole table.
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
- **Alternative 2:** resize the sim input by ×1.17 (to about 748×561, padded to a multiple of 16) so the apparent focal length matches NYU. Then the image itself carries consistent size cues, rather than correcting depth after the fact. It costs more compute, and the FOV is still wider (about 72° vs 63°).
- **Follow-up:** "What else breaks the transfer?" Rendering vs real-image appearance, a different camera height and pitch, blur from upsampling 320×240, and lens distortion (zero in the sim).

## 13. Seeds and the deep ensemble (β-NLL, 3 seeds)
- **Per-seed val results (last epoch):**

  | seed | AbsRel | RMSE | δ1 | val NLL |
  |---|---|---|---|---|
  | 0 | 0.114 | 0.417 | 0.897 | −0.21 |
  | 1 | 0.113 | 0.415 | 0.898 | −0.01 |
  | 2 | 0.112 | 0.413 | 0.901 | −0.15 |
  | **mean ± std** | **0.113 ± 0.001** | **0.415 ± 0.002** | **0.899 ± 0.002** | −0.12 ± 0.10 |

  - Depth accuracy is stable across seeds. Val NLL is not: it is dominated by a few confident-but-wrong pixels.
  - SILog (0.109, one seed) is about 4 seed-std better than β-NLL on AbsRel, so the accuracy cost of learning σ looks real but small. To confirm it, we'd need a second SILog seed.
- **Ensemble design:** the K heads share one frozen backbone, which runs once per image. The members form a mixture of Gaussians in log-depth: μ = mean μ_k, and σ² = mean σ_k² (aleatoric) + var μ_k (epistemic).
- **Alternatives:** MC-dropout (one model, cheaper, but often poorly calibrated); separate backbones per member (K× compute, and pointless when the backbone is frozen).
- **Seed check (Dec 21):** do seeds vary the data order **and** the augmentation, not just the initial weights? Yes.
  - `torch.manual_seed(cfg.seed)` drives the DataLoader shuffle.
  - Workers re-seed numpy from the torch base seed (PyTorch ≥ 1.9), so the `np.random` crop and flip differ per seed.
  - The logs agree: seed 0's epoch-4 spike (0.133) doesn't appear in seed 1 (0.115) or seed 2 (0.123). The shared spike earlier was NLL vs β-NLL at the *same* seed.
- **Known limitation:** a shared frozen backbone with 3 members underestimates epistemic uncertainty, so T is still fitted on the ensemble σ.
- **Evidence (val, Dec 21; pooled over 1.2M sampled pixels; T fitted on val):**

  | val | AbsRel | NLL | AUSE (AbsRel) | AUSE norm | AURG | T | cov ±1σ before → after | cov ±2σ before → after |
  |---|---|---|---|---|---|---|---|---|
  | single (s0) | 0.1135 | −0.21 → −1.53 | 0.0409 | 0.361 | 0.0301 | 2.30 | 0.374 → 0.719 | 0.656 → 0.949 |
  | 3-ensemble | **0.110** | −0.69 → **−1.56** | **0.0394** | 0.359 | 0.0292 | **2.04** | 0.414 → 0.719 | 0.710 → 0.949 |

  - **Accuracy:** the ensemble gains about 0.004 AbsRel, close to SILog's 0.109.
  - **Size of σ:** the ensemble needs a smaller T (2.04 vs 2.30), so it is less overconfident. After T, the NLL gap shrinks to 0.03. Most of the ensemble's raw NLL gain was σ *size*, not ranking.
  - **Ranking:** the σ ranking recovers about 43% of the random-to-oracle gap (AURG / (AURG + AUSE) = 0.030 / 0.070).
  - **Epistemic uncertainty adds no ranking value:** AUSE with aleatoric σ alone is 0.0393 vs 0.0394 with total σ. The median σ_epi / σ_ale is 0.39, so epistemic is only about 13% of the variance. That's expected with a shared frozen backbone.
  - **Heavy tails:** 3.7% (single) and 2.2% (ensemble) of pixels have |z| > 5, where a Gaussian predicts about 0.00006%. After T, ±2σ coverage is right (0.949 vs 0.954) but ±1σ is too high (0.719 vs 0.683). The residuals are heavier-tailed than Gaussian, and the tails inflate T, so the centre ends up slightly *under*confident. Fix options, not done: a Laplace likelihood, or fitting T to the ±1σ coverage.
  - **Per depth bin after T:** 0–2 m has the worst error (AbsRel 0.154–0.159) *and* the largest σ, and its coverage is right (0.67). 6–10 m is too wide (coverage 0.80). One global T can't fix how calibration varies with depth. The near range, which matters for collisions, is the well-calibrated one.
  - `check_combine_max_abs_diff` = 0.0000: Sumit's numpy `ensemble_combine` matches the torch ensemble.

## 14. Uncertainty reporting protocol
- **One checkpoint rule:** fixed schedule, last epoch. Fit T on **val** only, then report **test once**, with:
  - NLL and coverage at ±1σ/±2σ, before and after T
  - AUSE, raw and normalised (on AbsRel; AUSE-RMSE secondary)
  - AUSE and coverage per depth bin
- **Pooled vs per-image:** uncertainty metrics are pooled over sampled pixels (2,000 per image), while the headline AbsRel is a per-image mean. So curve[0] is close to the headline but not equal. Same eval mask for both.
- **T changes the size of σ, never its order,** so AUSE is unchanged by T (there's a unit test). Coverage above 0.683 means underconfident (T < 1); below means overconfident (T > 1).
- **Heavy-tail check:** T² = mean(z²) can be inflated by a few huge z. Report T alongside the coverage after T. If the ±1σ coverage after T is far *above* 0.683 while ±2σ is close, the tails are driving T.
- **TEST result (Dec 21; 654 Eigen frames, pooled 2,000 px per image; val T reused, nothing refit):**

  | test | AbsRel (pooled) | NLL before → after | AUSE | AUSE norm | AURG | T (from val) | cov ±1σ before → after | cov ±2σ before → after |
  |---|---|---|---|---|---|---|---|---|
  | single | 0.1085 | −0.29 → −1.54 | 0.0399 | 0.368 | 0.0264 | 2.30 | 0.375 → 0.723 | 0.661 → 0.955 |
  | 3-ensemble | **0.1051** | −0.79 → **−1.58** | **0.0375** | 0.357 | 0.0269 | 2.04 | 0.421 → 0.728 | 0.720 → 0.958 |

  - **Calibration transfers from val to test:** ±2σ is 0.955 / 0.958 vs the 0.954 target. ±1σ is over-covered by about 0.04, the same heavy-tail signature as on val.
  - The ensemble is better on AbsRel (−3%), AUSE (−6%) and NLL. Its ranking gain still doesn't come from epistemic σ: aleatoric-only AUSE is 0.0376 vs 0.0375 with total σ.
  - 0–2 m after T: coverage 0.69 / 0.70, so the collision range is calibrated.

## 15. Sim obstacles: glass test (decided Dec 21) → thin/dark obstacles headline, glass as a limitation test
- **Question:** does Gazebo Harmonic's depth camera model glass (transparent surfaces), so the "the network misses glass, σ should flag it" story can be tested?
- **Result (Dec 21):** a 1×1 m pane (85% transparent) was spawned 1 m in front of the TB4. The sim depth camera's centre patch went from 23.02 m (far wall) to **1.051 m**: Gazebo's depth camera treats glass as **solid**. The LiDAR costmap also marks it (visible in RViz). In the GUI the pane is almost invisible.
- **What this means:**
  - We get ground truth for the glass, and the RGB is close to "see-through" glass, so a monocular network should miss it. That's the realistic failure we wanted.
  - **But the LiDAR also sees it in the sim** (a real LiDAR often wouldn't). So the with-vs-without comparison runs must build the obstacle layer from **network depth only, with LiDAR removed from the costmap**. Otherwise the LiDAR avoids everything and the comparison measures nothing.
  - **Honest expectation:** nearly invisible glass gives the network no visual cue, so σ may *not* flag it. Ensembles and σ catch ambiguous appearance, not invisible objects. Glass is therefore reported as a known limitation test, not the headline.
- **Decision:** the headline obstacles are **thin and dark** (`sim/models/dark_pole.sdf`), plus glass as a secondary limitation test. Both have sim ground-truth depth.
- **Also noted:** the depot's far walls are about 23 m away, beyond the model's 10 m training range. The costmap node must cap the range (for example 5 m) and treat anything beyond it as unknown, not free.
- **Fallback:** if glass doesn't render believably, switch to thin and dark obstacles (chair legs, black poles, dark low boxes). These are known failure modes of monocular depth too, and the switch gets recorded here.



## 16. Sim metric scale: anchor it with the robot's known camera height (floor geometry)
- **Problem (Dec 21, `mp1.sim_infer` on Gazebo frames):** with ×0.855 focal normalisation, pred/true is still about **2.8**, flat across the left, centre and right of the image (3.26 uncorrected; focal length explains only the ×1.17 part).
  - The camera height measured from the ground-truth floor is **0.24 m**, vs about 1–1.5 m for NYU's handheld Kinect.
  - An oracle rescale (s\* = 0.355, ground truth used for diagnosis only) brings AbsRel from **1.60 to 0.23**. So the predicted **shape is right and only the global scale is wrong**.
  - σ doesn't cover a scale error this large (σ about ±10% vs a 180% error), because aleatoric σ trained on NYU can't see the domain shift. The pole is still flagged locally: its σ ranks in the 89th percentile at 1 m and the 100th at 3 m.
- **Fix:** for a level camera, a floor pixel at row v > cy is at Z_floor = fy·h/(v − cy). Take s = the median of Z_floor / Z_pred over floor rows (skipping 20 rows near the horizon and anything beyond 5 m), and use depth = s·Z_pred. The median makes it robust to obstacles on the floor. This uses only the intrinsics and the camera height from TF, no ground truth. (`src/mp1/scale_recovery.py`, hand-coded.)
- **Alternatives:**
  - Median scaling against ground truth: evaluation only, a cheat at runtime.
  - Fine-tuning on sim or low-camera data: the right long-term fix, out of scope.
  - Training with camera-height augmentation, or a camera-aware model such as Metric3D's canonical camera.
  - Scale from LiDAR points: would defeat the network-depth-only comparison.
- **Failure modes:** camera pitch ≠ 0 (correct via TF); ramps or uneven floors; a frame whose bottom half is mostly obstacles (the median breaks above 50% contamination); rows near the horizon.
- **Evidence (Dec 21, 3-seed ensemble, T = 2.04, `--focal scale floor`):**

  | frame | floor s | oracle s\* | AbsRel scale → floor (oracle) | pred/true after | pole GT → pred after floor | pole σ |
  |---|---|---|---|---|---|---|
  | pole 1 m | 0.352 | 0.359 | 1.603 → **0.225** (0.228) | 0.98 (L/C/R 1.00/0.98/0.97) | 1.04 → **1.04 m**, z +0.0 | ±26%, 89th pct |
  | pole 3 m | 0.340 | 0.352 | 1.655 → **0.234** (0.241) | 0.965 (0.98/0.96/0.95) | 3.04 → **1.53 m**, z +1.5 | ±57%, 100th pct |

  - Floor scale recovers the oracle to within 2–3% (residual s\* after floor = 1.02 / 1.04), using no ground truth. AbsRel matches the oracle.
  - The scene is fixed, but **the 3 m pole is not**: it's predicted at half its distance. Before the fix it was relatively too close as well (scene 2.84× too far, pole only 1.48×). At 3 m the pole is about 3 px wide at 320×240, below what a 1/4-resolution DPT head resolves, so its depth is a smear. σ marks it as the most uncertain pixel in the frame, and the ±2σ interval (0.6–3.8 m) contains the truth.
  - The error falls on the safe side (an obstacle reported nearer than it is → a phantom, early stop), but it's a costmap concern: the uncertainty-to-costmap rule should treat high-σ thin structures conservatively, not drop them.
  - δ1 is still only about 0.6, so a residual sim-to-NYU shape gap remains (texture, the blocky 320×240 render).
  - **Hidden by the < 5 m validation mask (seen in the figure):** the far walls (ground truth 10–23 m) are predicted at about 2–3 m after the floor fix. The network never outputs more than about 10 m (NYU's range), so after ×0.3 everything distant gets squashed to ≤ 3 m. In a costmap these become **phantom walls at about 3 m**. The floor band nearest the horizon (3–5 m) is also predicted too close with low σ (z ≫ 2 there, overconfident).
- **Costmap marking check (Dec 22, `marking_diagnostics`; height band 0.05–0.5 m; GT used only for scoring):** with the global scale, no range cap works. At 1.0 m there are no far phantoms, but 10–12% floor phantoms and the 1 m pole is just out of range. At 1.5 m, 84% of real obstacle pixels are marked, but 13–18% far phantoms and 31–33% floor phantoms. σ doesn't flag the phantoms (12–14% have σ > p90, vs 10% by chance).
- **Range-dependent fit `floor_fit` (ln Z_floor = a + b·ln Z_pred, robust; `--focal floorfit`):** b = **2.13 / 2.14** and e^a = 0.146 / 0.136, stable across both frames, so the network compresses log-depth about 2×.

  | | floor (global s) | floorfit (a, b) |
  |---|---|---|
  | scene AbsRel (1 m / 3 m frame) | 0.225 / 0.234 | **0.150 / 0.121** |
  | δ1 | 0.61 / 0.59 | **0.76 / 0.80** |
  | far phantoms @ 1.5 m / 2.0 m cap | 13–18% / 31–33% | **0% / 2%** |
  | floor phantoms @ 1.5 m | 31–33% | 10–12% |
  | 1 m pole (GT 1.04) | **1.04 m** | 1.45 m (too far: the unsafe direction) |
  | 3 m pole (GT 3.04) | 1.53 m | **3.42 m** |
  | real obstacle px marked @ 1.5 m (1 m frame) | **84%** | 17% |
  | σ p50 (×b) | ±23% | ±55% |

  0.64 m pole frame (Dec 22): b = 2.20 (b is stable at 2.13–2.20 over 3 frames, all the same scene and heading). Pole 0.64 → **0.89 m (floor)** / 1.09 m (floorfit): too far in BOTH. Across 0.64 / 1.04 / 3.04 m the 1-dial pole reads 0.89 / 1.04 / 1.53. The pole's own depth is compressed even more than the floor's (log span 0.55 vs 1.56 true), so a thin object's depth is weak regardless of the mapping. At a 1.5 m cap the pole is still marked (80% of its pixels), but about 25 cm too far.
  The stretch fixes far range but amplifies every near error by b ≈ 2 (and σ with it). Neither mapping alone works for the costmap. Rule decision pending (Sumit): e.g. position from the global scale, with floorfit as a far-phantom veto.
- **Follow-up:** only 2 frames from one scene: capture more varied frames before freezing the rule. Quantify the phantom-wall risk: median prediction where ground truth > 5 m, and the fraction of those pixels predicted < 3 m. The costmap's range cap probably needs to apply to the *prediction* at about 2–2.5 m, not 5 m. Also check that s stays stable frame to frame while driving (if it's noisy, smooth it with an EMA); move the pole to 2 m to find where the thin-object depth breaks down; feed this into the costmap rule (theory chat: Nav2 costmap layers).

## 17. Inference latency and deployment format (Dec 21, RTX 4060 Laptop, batch 1, 640×480)
- **Numbers** (`mp1.export_latency`: 10 warm-up runs, median of 50, `torch.cuda.synchronize()`):

  | | backbone | 1 head | ensemble K=3 |
  |---|---|---|---|
  | PyTorch fp32 | 46.9 ms | 10.0 ms | 78.3 ms (13 Hz) |
  | **PyTorch bf16 autocast** | **16.7 ms** | **7.2 ms** | **38.2 ms (26 Hz)** |
  | ONNX Runtime CUDA, fp32 (incl. host↔device copies) | | | 73.5 ms (14 Hz) |

- **Choice:** run the sim node with **PyTorch bf16, the shared-backbone ensemble**. 38 ms fits the 10 Hz camera (a 100 ms budget) with about 60% headroom.
- **Why the shared backbone:** a single model takes 24 ms, and three full models would take about 72 ms, so the ensemble gives uncertainty for **+60% cost instead of +200%**. The heads aren't free: 7.2 ms each, about 40% of the backbone, because the convolutions run up to 120×160 resolution.
- **ONNX:** the export works (dynamo, opset 18). ONNX Runtime matches PyTorch to a max |Δμ| of 9.7e-4 (log-depth, ≈ 0.1%) and is slightly faster than PyTorch fp32 even with the copies. It's kept as the portable artifact for TensorRT and Jetson. Gotcha: ORT's CUDA provider silently fell back to the CPU until `nvidia-curand` was installed and `ort.preload_dlls()` called. **Always check `sess.get_providers()`.**
- **Alternatives:** an fp16 ONNX or a TensorRT engine (likely < 30 ms; not needed at 10 Hz); K = 2 heads (saves about 7 ms, but the ensemble σ gets coarser).
- **Follow-up:** measure end-to-end node latency in ROS (decode + resize + inference + costmap publish), not only the model.

## 18. Uncertainty → costmap rule v1 (Dec 22), frozen on 3 sim frames; closed-loop check below
- **Rule** (`src/mp1/costmap_rule.py`, wired up by `sim/depth_costmap_node.py`). Each frame gives two clouds:
  - **MARK** (Nav2 source: marking only): pixels with height 0.10–0.5 m (from the 1-dial depth), z_near < 1.5 m, and the **2-dial depth < 2.0 m (veto)**, placed at the **near edge z_near·e^(−σ)**.
  - **CLEAR** (Nav2 source: clearing only): pixels with σ < 0.37 (≈ p90), z_near < 1.5 m, floor included.
- **Why:** each piece answers a measured failure (DECISIONS #16).
  - The veto: far phantoms 13–34% → ~2%.
  - The 10 cm floor: halves the floating-floor phantoms (a floor pixel must be >42% too close to mark, not >21%).
  - The near edge: the 0.64 m pole read 0.89 → ~0.71 m.
  - Mark-only for uncertain pixels: an unsure pixel can't erase a real obstacle (option D).
  - Option A (drop high σ) rejected: the 3 m pole is the most uncertain pixel. B applied to everything rejected: it floats floor points; here it only touches points already classed as obstacles.
- **Baseline "plain":** z_near (the same calibration), one source that marks and clears, Nav2 height band 0.05–0.5 m, 1.5 m range. No σ, no veto.
- **Setup:** the LiDAR is removed from both costmaps and from the collision monitor (`sim/make_nav2_params.py`), so obstacles come only from the network. AMCL still uses /scan for localisation.
- **Alternatives:** C (uncertain → unknown cost) needs Nav2 unknown-space tuning; per-object fusion over time (tracking) is the right v2.
- **Known limits:** tuned on 3 frames of one scene; misses obstacles < 10 cm; the 3 m pole is marked only within ~1.5 m.
- **Closed-loop evidence:** TBD. Robot at spawn → goal 4 m straight ahead, pole 2 m ahead (world −6, 0); goal set relative to the start pose because map ≠ Gazebo world frame. Columns: `run_trial.py` result, time, minimum clearance.

  | mode | result | time | min clearance |
  |---|---|---|---|
  | plain | **stuck**, fenced in like the rule (no TRIAL line recorded) | — | — |
  | rule | **TIMEOUT (stuck)**, 11 recoveries | 120 s, path 2.81 m | +1.49 m (never reached the pole) |

  - **Why the rule got stuck (RViz local costmap):** the robot **fenced itself in**. A horseshoe of lethal cells formed around it within about 1 m.
    - MARK points are mark-only and are placed at the near edge (pulled closer).
    - Every recovery spin adds new floor and wall phantoms in a new direction.
    - The CLEAR rays run from the camera (0.24 m) down to the floor, so they never pass through phantom voxels above about 0.24 m. Those marks persist.
  - The first attempt also ran the controller at 6.5 Hz instead of 20 Hz, because the full-resolution clouds starved the CPU. Fixed with a pixel stride of 4. The rule got stuck again afterwards, so CPU wasn't the cause.
  - **Plain got stuck the same way.** So the blocker is the phantom rate of the domain-shifted depth itself, not only the rule's mark-only asymmetry. Network-only navigation isn't viable with this model on a 0.24 m camera.
  - **Lesson:** "uncertain points may only mark" is safe against missed obstacles, but with a domain-shifted network the phantoms accumulate and nothing clears them. The asymmetry needs a decay, i.e. `observation_persistence` > 0 or a short-memory obstacle layer, and fewer phantoms to begin with.
  - **v2 fix path:** fine-tune on low-camera (sim) data so phantoms drop at the source; time-decayed marking; fuse with the LiDAR, so the network adds thin and overhanging obstacles the 2D scan misses instead of being the only sensor.

## 19. Sim fine-tuning of the heads (timeboxed: one day, Dec 22–23)
- **Why:** geometry fixed the global scale but not the phantoms. Both closed-loop modes got stuck (#18). The viewpoint gap (0.24 m camera, f 443.6, 30 m warehouse) needs data.
- **Data:** `sim/collect_dataset.py` teleports the TB4 to random level poses (`gz set_pose`) and saves RGB + GT depth: **depot** (train; last 10% = sim val) and **warehouse** (held-out world, test). No driving.
- **Training:** `mp1.finetune_sim`.
  - Each of the 3 heads starts from its NYU checkpoint, backbone frozen, β-NLL.
  - It alternates sim steps (input upsampled 320×240 → 640×480 exactly as at deployment; target valid 0.3–20 m) with NYU replay steps (795 labeled frames, weight 0.5), so the head doesn't forget NYU.
- **Deployment:** mode "none", with no focal factor and no floor scale. The floor scale should come out ≈ 1, a free sanity check.
- **Evaluation:** `mp1.sim_eval` on warehouse (never seen), NYU+floor vs sim-tuned. Report AbsRel, phantom rates at 1.5 m, and T fitted on depot val. NYU regression: `mp1.ensemble --split test` with the sim heads.
- **Stop rule:** if warehouse AbsRel isn't clearly below 0.225, or the robot still fences itself in, stop and ship #18 as is.
- **Results (Dec 23):**
  - Depot sim val AbsRel (raw NYU head → fine-tuned): 1.305 / 1.226 / 1.395 → **0.092 / 0.090 / 0.090** (3 heads). Most of the gain came in epoch 0, plateau by epoch 2. NYU replay loss crept −0.18 → −0.16 (mild forgetting; NYU test check pending).
  - **Warehouse (held-out world, 200 frames, GT < 10 m):**

    | model | AbsRel | δ1 | floor s | real obst. marked @1.5 m | far phantoms | floor phantoms | T_fit (raw σ) |
    |---|---|---|---|---|---|---|---|
    | NYU heads + ×0.855 + floor scale | 0.446 | 0.348 | 0.462 | 84.7% | 26.2% | 29.8% | 8.03 |
    | **sim-fine-tuned, raw** | **0.261** | **0.595** | **0.952** | 35.9% | **1.3%** | **1.9%** | 2.96 |

  - **Phantoms, the cause of the stuck robot, drop ~15×** (far 26 → 1.3%, floor 30 → 1.9%). Floor s ≈ 0.95: the head learned the robot's camera scale itself.
  - **Generalisation gap:** 0.09 (depot) vs 0.26 (warehouse). It partly memorised the depot: 1,350 frames from one building. More varied worlds would close it.
  - **Real-obstacle marking falls 85 → 36%.** The NYU number is inflated by squashed depth marking everything near, but 36% is a real risk: obstacles near the cap read too far. The costmap rule must handle it (near edge with σ, conservative cap).
  - **Closed loop, plain baseline + fine-tuned heads (depot, T = 1.22 from depot val, where ±1σ/±2σ = 0.681/0.954):** **SUCCEEDED** in 8.6 s, path 3.80 m for a 4 m goal. Sumit also dropped random obstacles and it navigated. **No more fencing-in.** The clearance number (−0.16 m) is invalid: the trial then used the map frame with a mis-clicked heading (168°). `run_trial.py` now uses odom. The rerun was skipped.
  - **Stop rule:** the warehouse AbsRel 0.261 is not below the 0.225 threshold. That threshold came from 3 depot frames with a < 5 m mask, not comparable; the fair same-frames baseline is 0.446. The second criterion (does the robot still fence itself in?) is next.
