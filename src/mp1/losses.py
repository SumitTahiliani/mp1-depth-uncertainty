"""Training losses on log-depth.  >>> HAND-CODED BY SUMIT <<<

Conventions (shared by both losses):
  mu, s, gt_depth, mask : all (B, 1, H, W), same H, W
  mu    : predicted log-depth (natural log, metres)
  s     : predicted log-variance of log-depth
  gt    : depth in metres; 0 where raw depth has holes
  mask  : bool, True where the pixel counts (dataset's `valid`)
  Reduction: mean over ALL valid pixels of the whole batch (pooled), as BTS does.

PITFALL (raw depth has zeros): never compute log(gt) on the full tensor and then
mask -- log(0) = -inf, and -inf * 0 = nan, which poisons the gradients even for
masked pixels. Select valid pixels FIRST (mu[mask], gt[mask]), then take log.
"""

import torch


def silog_loss(mu: torch.Tensor, gt_depth: torch.Tensor, mask: torch.Tensor,
               lam: float = 0.85, eps: float = 1e-8) -> torch.Tensor:
    """Scale-invariant log loss (Eigen et al. 2014), as used by BTS/AdaBins.

        d_i = mu_i - log(gt_i)                     over valid pixels
        L   = sqrt( mean(d^2) - lam * mean(d)^2 )

    We use the sqrt but NOT the x10 factor of BTS/AdaBins. A constant factor only
    rescales gradients, and Adam's update is (nearly) invariant to that.
    lam=1 -> fully scale-invariant (a global scale error costs 0);
    lam=0 -> plain RMSE in log space. 0.85 keeps most of the invariance but still
    penalises a wrong absolute scale a little.
    eps: clamp the term inside sqrt to >= eps (the sqrt gradient blows up at 0).

    Returns a scalar tensor.
    """
    valid_pixels = mu[mask]
    valid_gt_pixels = gt_depth[mask]

    d_i = valid_pixels - torch.log(valid_gt_pixels)

    d_squared = torch.pow(d_i, 2)

    L = torch.sqrt(torch.clamp(torch.mean(d_squared) - lam * torch.pow(torch.mean(d_i),2), eps))

    return L 


def gaussian_nll_loss(mu: torch.Tensor, s: torch.Tensor, gt_depth: torch.Tensor,
                      mask: torch.Tensor, beta: float = 0.0,
                      s_min: float = -10.0, s_max: float = 10.0) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL on log-depth (constant 0.5*log(2*pi) dropped).

        y   = log(gt)
        s   = clamp(s, s_min, s_max)
        nll = 0.5 * ( (y - mu)^2 * exp(-s) + s )      per valid pixel

    beta-NLL (Seitzer et al., ICLR 2022), used when beta > 0:
        loss = nll * stopgrad( exp(s) ** beta )        # = sigma^(2*beta), detached
    beta=0 -> plain NLL; beta=0.5 is the paper's recommended value. It stops the
    model from "giving up" on hard pixels by inflating their variance.

    Returns a scalar tensor (mean over valid pixels).
    """
    # 1. Keep only valid pixels -> all three become (N,). Masking BEFORE log avoids log(0).
    mu_v = mu[mask]
    s_v = s[mask]
    gt_v = gt_depth[mask]

    # 2. Bound the log-variance: exp(-s) overflows for very negative s, and the
    #    variance can't run off to infinity for very positive s.
    s_v = torch.clamp(s_v, s_min, s_max)

    # 3. Residual in log space.
    r = torch.log(gt_v) - mu_v

    # 4. Per-pixel NLL. exp(-s) = 1/variance: big variance -> errors are cheap,
    #    but the "+ s" term charges for claiming big variance.
    nll = 0.5 * (r ** 2 * torch.exp(-s_v) + s_v)

    # 5. beta-NLL: re-weight each pixel by variance^beta. Detached, so the weight
    #    only rescales gradients and can't itself be "optimised" by changing s.
    if beta > 0:
        nll = nll * torch.exp(s_v).detach() ** beta

    # 6. Mean over all valid pixels in the batch.
    return nll.mean()
