"""DPT-lite depth head.  >>> HAND-CODED BY SUMIT <<<

Pipeline (shapes for ViT-S, input 480x640, patch 16 -> 30x40 grid, features=64):

  backbone taps          4 x (B, 384, 30, 40)
        | Reassemble (one per level)
        v
  level 1  (1/4)   (B, 64, 120, 160)
  level 2  (1/8)   (B, 64,  60,  80)
  level 3  (1/16)  (B, 64,  30,  40)
  level 4  (1/32)  (B, 64,  15,  20)
        | Fusion, coarse -> fine:  f4 = Fuse(l4)            -> (B, 64,  30,  40)
        |                          f3 = Fuse(f4, skip=l3)   -> (B, 64,  60,  80)
        |                          f2 = Fuse(f3, skip=l2)   -> (B, 64, 120, 160)
        |                          f1 = Fuse(f2, skip=l1)   -> (B, 64, 240, 320)  (x2)
        v
  OutputHead               (B, 2, 480, 640)  -> mu = [:, 0:1], s = [:, 1:2]

Widths follow Depth Anything V2 (verified against their model_configs):
    vits: features=64,  out_channels=[48, 96, 192, 384]
    vitb: features=128, out_channels=[96, 192, 384, 768]

Expected TRAINABLE parameter count of DPTHead (see tests/test_head.py):
    ViT-S config (in_dim 384): 2,657,762
    ViT-B config (in_dim 768): 10,601,314
If yours differs, compare layer by layer with the breakdown in the test file.
The exact layer specs (kernel, stride, bias) below are what produce these numbers.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F


class Reassemble(nn.Module):
    """One backbone level -> one fusion-ready feature map.

    Layers, in order (all must be registered in __init__):
      1. BatchNorm2d(in_dim)                         -- tames the outlier channels
      2. Conv2d(in_dim, out_ch, kernel 1, bias=True) -- project channels
      3. resample by `scale`:
           scale=4   -> ConvTranspose2d(out_ch, out_ch, kernel 4, stride 4, bias=True)
           scale=2   -> ConvTranspose2d(out_ch, out_ch, kernel 2, stride 2, bias=True)
           scale=1   -> nn.Identity()
           scale=0.5 -> Conv2d(out_ch, out_ch, kernel 3, stride 2, padding 1, bias=True)
      4. Conv2d(out_ch, features, kernel 3, padding 1, bias=False) -- to common width

    Shapes (ViT-S, level 1): (B,384,30,40) -BN-> same -1x1-> (B,48,30,40)
                             -x4-> (B,48,120,160) -3x3-> (B,64,120,160)
    """

    def __init__(self, in_dim: int, out_ch: int, features: int, scale: float):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_dim)
        self.project = nn.Conv2d(in_dim, out_ch, kernel_size=1)

        if scale == 4:
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=4, stride = 4)
        elif scale == 2:
            self.resample = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride = 2)
        elif scale == 1: 
            self.resample = nn.Identity()
        elif scale == 0.5:
            self.resample = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride = 2, padding = 1)
        else:
            raise ValueError("Scale is not one of acceptable inputs")

        self.to_features = nn.Conv2d(out_ch, features, kernel_size=3, padding=1, bias=False)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.norm(x)
        out = self.project(out)
        out = self.resample(out)
        out = self.to_features(out)

        return out

class ResidualConvUnit(nn.Module):
    """RCU: out = x + conv2(relu(conv1(relu(x)))). Shape-preserving.

    Both convs: Conv2d(features, features, kernel 3, padding 1, bias=True). No BN.

    PITFALL: do NOT use nn.ReLU(inplace=True) on the first ReLU -- it would
    overwrite x, and the residual `x + ...` would then add the ReLU'd x.
    """

    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, kernel_size = 3, padding = 1)
        self.conv2 = nn.Conv2d(features, features, kernel_size =3, padding = 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x)
        out = self.conv1(out)
        out = F.relu(out)
        out = self.conv2(out)
        return x + out

class FusionBlock(nn.Module):
    """Merge the coarser path with this level's skip, then upsample.

        out = x
        if skip is given: out = out + rcu_skip(skip)
        out = rcu_out(out)
        out = upsample(out)            # to `size` if given, else x2
        out = out_conv(out)            # Conv2d(features, features, kernel 1, bias=True)

    Create `rcu_skip` ONLY when has_skip=True (the coarsest block has no skip).
    Upsample: F.interpolate(mode="bilinear", align_corners=True), as in DPT / DAv2.
    Passing `size` (the next level's H, W) instead of scale 2 makes this robust to
    odd grid sizes: a 27x34 grid gives a 14x17 level-4 map (stride-2 conv rounds
    up), and x2 = 28x34 would not match level 3 (27x34). For 30x40 both work.
    """

    def __init__(self, features: int, has_skip: bool):
        super().__init__()
        if has_skip:
            self.rcu_skip = ResidualConvUnit(features)
        self.rcu_out = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features,features, kernel_size=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None,
                size: tuple[int, int] | None = None) -> torch.Tensor:
        out = x 
        if skip is not None:
            out = out + self.rcu_skip(skip)
        out = self.rcu_out(out)

        if size is None:
            out = F.interpolate(out, scale_factor=2 , mode="bilinear", align_corners=True)
        else:
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)

        out = self.out_conv(out)   # mix channels after upsampling
        return out

class OutputHead(nn.Module):
    """(B, features, h, w) -> (B, 2, H_in, W_in): channel 0 = mu (log-depth),
    channel 1 = s (log-variance). NO final activation: both are unbounded reals.

      conv1: Conv2d(features, features // 2, kernel 3, padding 1, bias=True)
      upsample to out_hw (bilinear, align_corners=True)
      conv2: Conv2d(features // 2, 32, kernel 3, padding 1, bias=True)
      ReLU
      conv3: Conv2d(32, 2, kernel 1, bias=True)

    Optional (recommended) init: set conv3.bias[0] = log(2.5) (~mean NYU depth in
    metres) and conv3.bias[1] = 0, so training starts from a sensible depth and
    unit variance. Do it under torch.no_grad().
    """

    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features // 2, kernel_size=3, padding=1)  # 64 -> 32
        self.conv2 = nn.Conv2d(features // 2, 32, kernel_size=3, padding=1)        # refine at full res
        self.conv3 = nn.Conv2d(32, 2, kernel_size=1)                               # per-pixel (mu, s)

        # Start from a sensible prediction: depth ~2.5 m everywhere (mu = log 2.5),
        # variance 1 (s = 0). no_grad: this is an init, not part of the graph.
        with torch.no_grad():
            self.conv3.bias[0] = math.log(2.5)
            self.conv3.bias[1] = 0.0

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        out = self.conv1(x)                                   # (B, 32, 240, 320)
        out = F.interpolate(out, size=out_hw, mode="bilinear", align_corners=True)  # (B, 32, 480, 640)
        out = F.relu(self.conv2(out))                         # (B, 32, 480, 640)
        return self.conv3(out)                                # (B, 2, 480, 640), no activation:
                                                              # mu and s are unbounded reals


class DPTHead(nn.Module):
    """Full head: 4 backbone maps -> (mu, s), each (B, 1, H_in, W_in).

    Build:
      reassemble: nn.ModuleList of 4 Reassemble, scales (4, 2, 1, 0.5), out_ch from out_channels
      fusion:     nn.ModuleList of 4 FusionBlock; the one for level 4 has has_skip=False
      output:     OutputHead(features)

    Forward:
      l1..l4 = reassemble[i](feats[i])
      f4 = fuse4(l4, size=l3.shape[-2:])
      f3 = fuse3(f4, skip=l3, size=l2.shape[-2:])
      f2 = fuse2(f3, skip=l2, size=l1.shape[-2:])
      f1 = fuse1(f2, skip=l1)                       # size=None -> x2
      out = output(f1, out_hw)
      return out[:, 0:1], out[:, 1:2]
    """

    def __init__(self, in_dim: int, features: int = 64,
                 out_channels: tuple[int, int, int, int] = (48, 96, 192, 384)):
        super().__init__()
        scales = (4, 2, 1, 0.5)   # level 1..4 -> 1/4, 1/8, 1/16, 1/32 of the image
        # ModuleList (not a Python list) so .parameters() / .to() / state_dict see them.
        self.reassemble = nn.ModuleList(
            [Reassemble(in_dim, oc, features, sc) for oc, sc in zip(out_channels, scales)]
        )
        # fusion[i] handles level i+1; the coarsest (level 4) has nothing coarser to merge.
        self.fusion = nn.ModuleList(
            [FusionBlock(features, has_skip=(i < 3)) for i in range(4)]
        )
        self.output = OutputHead(features)

    def forward(self, feats: list[torch.Tensor], out_hw: tuple[int, int]
                ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reassemble: 4 x (B, C, 30, 40) -> 120x160, 60x80, 30x40, 15x20, all `features` ch.
        l1, l2, l3, l4 = [r(f) for r, f in zip(self.reassemble, feats)]

        # Fusion, coarse -> fine. Each block outputs exactly the next level's size.
        f4 = self.fusion[3](l4, size=l3.shape[-2:])           # -> 30x40
        f3 = self.fusion[2](f4, skip=l3, size=l2.shape[-2:])  # -> 60x80
        f2 = self.fusion[1](f3, skip=l2, size=l1.shape[-2:])  # -> 120x160
        f1 = self.fusion[0](f2, skip=l1)                      # -> 240x320 (x2)

        out = self.output(f1, out_hw)                         # (B, 2, H, W)
        return out[:, 0:1], out[:, 1:2]                       # mu, s; 0:1 keeps the channel dim
