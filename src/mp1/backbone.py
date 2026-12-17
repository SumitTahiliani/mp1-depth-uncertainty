"""Frozen ViT backbone (DINOv3 or DINOv2) that returns 4 intermediate feature maps.

Token layout coming out of the ViT, for a 480x640 input and patch 16:
    [CLS, reg_1..reg_R, patch_(0,0), patch_(0,1), ..., patch_(29,39)]
     1  +     R       +            30*40 = 1200 patch tokens
DINOv3 has R = 4 register tokens; DINOv2 (non-"reg" variants) has R = 0.
Patches are row-major, so dropping the 1+R prefix tokens and reshaping to
(h, w) = (H/16, W/16) recovers the spatial grid.

`hidden_states` from HF has num_layers + 1 entries:
    hidden_states[0]  = patch embeddings (before any block)
    hidden_states[k]  = output of block k  (k = 1..num_layers)
So layers=(3, 6, 9, 12) on a 12-block ViT-S/B = the DPT choice of evenly spaced
depths: early layers carry edges/texture, late layers carry semantics.

Note on indexing: the DINOv3 paper counts blocks from 0, so its "[2, 5, 8, 11]"
is hidden_states[3, 6, 9, 12] here. Same layers, different counting.

READ CAREFULLY (DINOv3 App. A.2 / D.11): a few channels carry huge, meaningless
values. The paper's depth head applies the model's final LayerNorm to the LAST
layer only, and a trainable BatchNorm to the intermediate ones. So this frozen
module applies the final norm only to the last block's output and returns the
intermediate levels raw; the BatchNorm lives in the (trainable) head.

Ablation flag `final_norm_on`:
    "last" (default): final LayerNorm on the last tapped layer only
    "all"           : final LayerNorm on all four tapped layers
The head's BatchNorm is applied to all four levels in both variants.
"""

import torch
from torch import nn
from transformers import AutoModel

DINOV3_S = "facebook/dinov3-vits16-pretrain-lvd1689m"
DINOV3_B = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINOV2_S = "facebook/dinov2-small"   # for the v2-vs-v3 ablation (patch 14)


class FrozenBackbone(nn.Module):
    def __init__(
        self,
        model_id: str = DINOV3_S,
        layers: tuple[int, ...] = (3, 6, 9, 12),
        final_norm_on: str = "last",   # "last" | "all"
    ):
        super().__init__()
        assert final_norm_on in ("last", "all")
        self.final_norm_on = final_norm_on
        self.model = AutoModel.from_pretrained(model_id)
        self.model.requires_grad_(False)
        self.model.eval()

        cfg = self.model.config
        self.layers = layers
        self.patch_size: int = cfg.patch_size
        self.embed_dim: int = cfg.hidden_size
        self.num_prefix: int = 1 + getattr(cfg, "num_register_tokens", 0)
        # DINOv3 names its final norm `norm`, DINOv2 names it `layernorm`.
        self.final_norm = getattr(self.model, "norm", None) or getattr(self.model, "layernorm")

    def train(self, mode: bool = True):
        # Keep the backbone in eval mode even when the parent model calls .train().
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """x: (B, 3, H, W) normalised. Returns len(layers) tensors of shape (B, C, H/p, W/p)."""
        B, _, H, W = x.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, f"input {H}x{W} not divisible by patch {p}"
        h, w = H // p, W // p

        out = self.model(pixel_values=x, output_hidden_states=True)
        feats = []
        last_block = self.model.config.num_hidden_layers
        for k in self.layers:
            t = out.hidden_states[k]                      # (B, 1+R+h*w, C)
            if self.final_norm_on == "all" or k == last_block:
                t = self.final_norm(t)
            t = t[:, self.num_prefix:]                  # (B, h*w, C) patch tokens only
            t = t.transpose(1, 2).reshape(B, self.embed_dim, h, w)
            feats.append(t)
        return feats
