"""Frozen backbone + trainable DPT head = the depth model."""

import torch
import torch.nn.functional as F
from torch import nn

from mp1.backbone import DINOV2_S, DINOV3_B, DINOV3_S, FrozenBackbone
from mp1.head import DPTHead

# name -> (HF model id, head features, head out_channels)   (DAv2 widths)
PRESETS = {
    "dinov3_vits16": (DINOV3_S, 64, (48, 96, 192, 384)),
    "dinov3_vitb16": (DINOV3_B, 128, (96, 192, 384, 768)),
    "dinov2_vits14": (DINOV2_S, 64, (48, 96, 192, 384)),
}


class DepthModel(nn.Module):
    def __init__(self, preset: str = "dinov3_vits16", final_norm_on: str = "last"):
        super().__init__()
        model_id, features, out_channels = PRESETS[preset]
        self.backbone = FrozenBackbone(model_id, final_norm_on=final_norm_on)
        self.head = DPTHead(self.backbone.embed_dim, features, out_channels)

    def forward(self, image: torch.Tensor, out_hw: tuple[int, int] | None = None):
        """image (B,3,h,w) -> mu, s at (B,1,*out_hw). out_hw defaults to the input size.
        out_hw differs from (h, w) only in the DINOv2 ablation (resized input)."""
        h, w = image.shape[-2:]
        mu, s = self.head(self.backbone(image), out_hw=(h, w))
        if out_hw is not None and tuple(out_hw) != (h, w):
            mu = F.interpolate(mu, size=out_hw, mode="bilinear", align_corners=False)
            s = F.interpolate(s, size=out_hw, mode="bilinear", align_corners=False)
        return mu, s

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
