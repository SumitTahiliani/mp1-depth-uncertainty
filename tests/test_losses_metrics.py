"""Tiny tests for the hand-coded losses and metrics. Every expected value can be
checked by hand -- the arithmetic is in the comments.

    uv run pytest tests/test_losses_metrics.py -v
"""

import math

import pytest
import torch

from mp1.losses import gaussian_nll_loss, silog_loss
from mp1.metrics import depth_metrics


def t4(xs):
    """list of 4 numbers -> (1, 1, 1, 4) tensor, the (B, 1, H, W) layout."""
    return torch.tensor(xs, dtype=torch.float32).view(1, 1, 1, -1)


GT = [1.0, 2.0, 4.0, 8.0]
ALL = torch.ones(1, 1, 1, 4, dtype=torch.bool)


# ---------------- SILog ----------------
def test_silog_constant_offset():
    # d = 0.1 everywhere: mean(d^2)=0.01, mean(d)^2=0.01
    # L = sqrt(0.01 - 0.85*0.01) = sqrt(0.0015) = 0.038730
    mu = torch.log(t4(GT)) + 0.1
    assert silog_loss(mu, t4(GT), ALL).item() == pytest.approx(0.038730, abs=1e-5)


def test_silog_fully_scale_invariant_when_lambda_1():
    # lam=1: a pure global scale error (constant d in log space) costs ~0 (only sqrt(eps))
    mu = torch.log(t4(GT)) + 0.1
    assert silog_loss(mu, t4(GT), ALL, lam=1.0).item() == pytest.approx(0.0, abs=1e-3)


def test_silog_zero_mean_error():
    # d = [0.2, -0.2, 0.2, -0.2]: mean(d^2)=0.04, mean(d)=0 -> L = 0.2
    mu = torch.log(t4(GT)) + t4([0.2, -0.2, 0.2, -0.2])
    assert silog_loss(mu, t4(GT), ALL).item() == pytest.approx(0.2, abs=1e-5)


def test_silog_ignores_holes_and_stays_finite():
    # 5th pixel is a raw-depth hole (gt=0), masked out -> same answer, finite grads
    gt = torch.tensor([1.0, 2.0, 4.0, 8.0, 0.0]).view(1, 1, 1, 5)
    mask = gt > 0
    mu = torch.zeros_like(gt)
    mu[..., :4] = torch.log(gt[..., :4]) + 0.1
    mu.requires_grad_(True)
    loss = silog_loss(mu, gt, mask)
    loss.backward()
    assert loss.item() == pytest.approx(0.038730, abs=1e-5)
    assert torch.isfinite(mu.grad).all()


# ---------------- Gaussian NLL ----------------
def nll_case(r, s, beta=0.0):
    """Single pixel with residual y - mu = r and log-variance s."""
    gt = torch.tensor([2.0]).view(1, 1, 1, 1)
    mu = torch.log(gt) - r
    s = torch.tensor([s]).view(1, 1, 1, 1)
    return gaussian_nll_loss(mu, s, gt, gt > 0, beta=beta).item()


def test_nll_perfect_unit_variance():
    assert nll_case(0.0, 0.0) == pytest.approx(0.0, abs=1e-6)          # 0.5*(0 + 0)


def test_nll_residual_1():
    assert nll_case(1.0, 0.0) == pytest.approx(0.5, abs=1e-6)          # 0.5*(1*1 + 0)


def test_nll_optimal_variance():
    # r=2, s=log 4 (variance = r^2 = 4): 0.5*(4/4 + ln 4) = 0.5*(1 + 1.386294) = 1.193147
    assert nll_case(2.0, math.log(4)) == pytest.approx(1.193147, abs=1e-5)


def test_nll_gradient_zero_at_optimal_variance():
    # dNLL/ds = 0.5*(1 - r^2 e^{-s}) = 0 at s = log r^2
    gt = torch.tensor([2.0]).view(1, 1, 1, 1)
    mu = torch.log(gt) - 2.0
    s = torch.tensor([math.log(4)]).view(1, 1, 1, 1).requires_grad_(True)
    gaussian_nll_loss(mu, s, gt, gt > 0).backward()
    assert s.grad.item() == pytest.approx(0.0, abs=1e-5)


def test_beta_nll_weight():
    # weight = exp(s)^0.5 = 4^0.5 = 2 -> 2 * 1.193147 = 2.386294
    assert nll_case(2.0, math.log(4), beta=0.5) == pytest.approx(2.386294, abs=1e-5)


def test_nll_clamps_s():
    # s=50 is clamped to 10; r=0 -> 0.5*(0 + 10) = 5
    assert nll_case(0.0, 50.0) == pytest.approx(5.0, abs=1e-5)


# ---------------- Metrics ----------------
def test_metrics_hand_values():
    # truth [1,2,4,8], pred [1.1,1.8,5,8.4]
    # abs_rel = (0.1/1 + 0.2/2 + 1/4 + 0.4/8)/4 = (0.1+0.1+0.25+0.05)/4 = 0.125
    # rmse    = sqrt((0.01+0.04+1+0.16)/4) = sqrt(0.3025) = 0.55
    # ratios  = 1.1, 1.111, 1.25, 1.05 -> strict < 1.25 -> 3/4 = 0.75
    m = depth_metrics(torch.tensor([1.1, 1.8, 5.0, 8.4]), torch.tensor(GT),
                      torch.ones(4, dtype=torch.bool))
    assert m["abs_rel"] == pytest.approx(0.125, abs=1e-6)
    assert m["rmse"] == pytest.approx(0.55, abs=1e-6)
    assert m["delta1"] == pytest.approx(0.75, abs=1e-6)
    assert all(isinstance(v, float) for v in m.values())


def test_metrics_respect_mask():
    # extra hole pixel (gt=0) must be ignored, else abs_rel divides by 0
    gt = torch.tensor([1.0, 2.0, 4.0, 8.0, 0.0])
    pred = torch.tensor([1.1, 1.8, 5.0, 8.4, 3.0])
    m = depth_metrics(pred, gt, gt > 0)
    assert m["abs_rel"] == pytest.approx(0.125, abs=1e-6)
