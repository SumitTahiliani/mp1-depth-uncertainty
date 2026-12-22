# MP1 system map (my interview script, written in my own words)

One section per file: what it does, why it's built that way, one number I can quote.

## 1. Data (`src/mp1/data.py`)
- data.py takes in the images from the NYU dataset (RGB images and corresponding depth maps) and goes through augmentations like horizontal flip. Never a vertical flip, because the model implicitly correlates the floor with the bottom of the image, and a vertical flip destroys that prior. (The same prior broke on the robot's 0.24 m camera.)
- It produces a `valid` mask: depth not 0 and within a range (0.001–10 m). The loss uses it. The `eval` mask = valid AND inside the standard Eigen crop (78% of the image), used by the metrics so numbers compare with papers.
- Images from the same room might be adjacent, which would be akin to data leakage. So we split by room: each whole room goes to either train or val, and val measures performance on rooms never seen in training.

## 2. Backbone (`src/mp1/backbone.py`)
- Out of the backbone we get 30×40 = 1200 tokens per image (each token summarises one 16×16 pixel patch), and each token is a vector of 768 numbers. So each tapped map is (768, 30, 40) = 921,600 numbers, and there are 4 such maps.
- We don't just take the output of layer 12. We also tap layers 3, 6 and 9, so we get fine-grained information (edges, texture) from the earlier layers and the overall view (semantics) from the later stages.
- It's frozen because DINOv3 was already trained on 1.7B images, so it understands what images are. We just attach a depth head to it and train only the head (10.6M parameters) on a smaller dataset. Frozen also means it runs once per frame and all 3 ensemble heads share it (16.7 ms of 38 ms).

## 3. DPT head (`src/mp1/head.py`)
- The decoder expects a pyramid, but the transformer gives same-sized maps (30×40). So we upsample the earlier layers (×4 → 120×160, ×2 → 60×80) and downsample the later one (×½ → 15×20): fine detail lives in big maps, scene context in small ones.
- Fusion goes from coarse to fine: we start with an overall understanding of the scene (15×20) and then add finer and finer details (skips from l3, l2, l1), ending at 240×320. Then the output head upsamples to 480×640 and gives 2 channels: μ (log-depth) and s (log-variance), with no final activation.
- Limitation I can quote: the finest backbone detail is at 1/4 resolution, so a ~6 px wide pole is ~1.5 cells and gets smeared (the 3 m pole in sim).

## 4. Loss (`src/mp1/losses.py`)
- SILog forgives a global scale error (everything 2× off → 0.27 instead of a big loss), because single-image scale is ambiguous; it punishes shape errors.
- Gaussian NLL = ½(r²·e^(−s) + s): the network predicts its own error size (σ = |r| is the best answer).
- Plain NLL gives up on hard pixels: it raises s, e^(−s) goes towards 0, so the error term vanishes and the depth stops learning there. β-NLL weights each pixel by σ so hard pixels still count (val AbsRel 0.117 → 0.113).
- [Claude's wording, not yet my own: revisit after the video] `.detach()` on the β weight: σ sets how much a pixel counts, but the network can't game it by lowering s just to shrink the weight. Without it, σ would stop meaning "my error size".

## 5. Training loop (`src/mp1/train.py`)
- AdamW, lr 2e-4, 8 epochs × 2,764 steps (22,115 frames / batch 8), bf16, grad clip 1.0.
- Warmup before cosine because we don't want the randomly initialised head weights to jump around at a high lr. We slowly ramp up over 500 steps to stabilise training, then cosine decays to 0.
- Report the last epoch, not the best: the best might have noise (e.g. from BatchNorm statistics), so it's not really accurate. My SILog "best" epoch (0.103) was really 0.112 after precise-BN, worse than the last epoch (0.107). Picking the max of noisy numbers picks luck.

## 6. Evaluation + uncertainty (`src/mp1/evaluate.py`, `uncertainty.py`, `ensemble.py`)

## 7. Sim inference (`src/mp1/sim_infer.py`, `scale_recovery.py`)

## 8. Sim fine-tune + costmap (`finetune_sim.py`, `costmap_rule.py`)
