"""Shape and parameter-count checkpoints for the hand-coded DPT head.
Runs on CPU with random features; no backbone or data needed.

    uv run pytest tests/test_head.py -v

Trainable-parameter breakdown, ViT-S config (in_dim=384, features=64,
out_channels=[48, 96, 192, 384]). "w+b" = weights + biases.

  Reassemble (x4 levels)
    BatchNorm2d(384) weight+bias           4 x 768                =     3,072
    1x1 conv 384->oc (w+b)                 18,480 + 36,960
                                           + 73,920 + 147,840     =   277,200
    resample: ConvT 48 k4s4  (w+b)         36,912
              ConvT 96 k2s2  (w+b)         36,960
              Identity                     0
              Conv 384 k3s2  (w+b)         1,327,488              = 1,401,360
    3x3 conv oc->64 (no bias)              27,648 + 55,296
                                           + 110,592 + 221,184    =   414,720
  Fusion
    RCU = 2 x (3x3 conv 64->64, w+b)       73,856 each
    out_conv 1x1 64->64 (w+b)              4,160
    level 4 (no skip): 1 RCU + out_conv    78,016
    levels 3,2,1: 2 RCU + out_conv         3 x 151,872            =   533,632 (total)
  OutputHead
    3x3 64->32 (w+b)  18,464 ; 3x3 32->32 (w+b) 9,248 ; 1x1 32->2 (w+b) 66 =  27,778
                                                                   ----------
                                                          TOTAL    2,657,762

BatchNorm running_mean / running_var are buffers, not parameters -> not counted.
"""

import torch

from mp1.head import DPTHead, FusionBlock, OutputHead, Reassemble, ResidualConvUnit


def n_trainable(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def feats(B=2, C=384, h=30, w=40):
    return [torch.randn(B, C, h, w) for _ in range(4)]


def test_reassemble_shapes():
    x = torch.randn(2, 384, 30, 40)
    expected = {4: (120, 160), 2: (60, 80), 1: (30, 40), 0.5: (15, 20)}
    for (scale, hw), oc in zip(expected.items(), [48, 96, 192, 384]):
        y = Reassemble(384, oc, 64, scale)(x)
        assert y.shape == (2, 64, *hw), f"scale {scale}: got {tuple(y.shape)}"


def test_rcu_preserves_shape_and_input():
    x = torch.randn(2, 64, 15, 20)
    x_copy = x.clone()
    y = ResidualConvUnit(64)(x)
    assert y.shape == x.shape
    assert torch.equal(x, x_copy), "RCU modified its input in place (inplace ReLU?)"


def test_fusion_shapes():
    coarse = torch.randn(2, 64, 15, 20)
    assert FusionBlock(64, has_skip=False)(coarse, size=(30, 40)).shape == (2, 64, 30, 40)
    x, skip = torch.randn(2, 64, 120, 160), torch.randn(2, 64, 120, 160)
    assert FusionBlock(64, has_skip=True)(x, skip=skip).shape == (2, 64, 240, 320)


def test_output_head_shape():
    y = OutputHead(64)(torch.randn(2, 64, 240, 320), out_hw=(480, 640))
    assert y.shape == (2, 2, 480, 640)


def test_dpt_head_vits():
    head = DPTHead(384, 64, (48, 96, 192, 384))
    mu, s = head(feats(), out_hw=(480, 640))
    assert mu.shape == (2, 1, 480, 640) and s.shape == (2, 1, 480, 640)
    assert n_trainable(head) == 2_657_762, n_trainable(head)


def test_dpt_head_vitb_param_count():
    assert n_trainable(DPTHead(768, 128, (96, 192, 384, 768))) == 10_601_314


def test_gradients_reach_every_parameter():
    head = DPTHead(384, 64, (48, 96, 192, 384))
    mu, s = head(feats(), out_hw=(480, 640))
    (mu.mean() + s.mean()).backward()
    missing = [n for n, p in head.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"
