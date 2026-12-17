"""Depth metrics for ONE image.  >>> HAND-CODED BY SUMIT <<<

The eval harness (mp1/evaluate.py, boilerplate) does, per image:
    mu -> resize to GT resolution (bilinear) -> depth = exp(mu)
       -> clip to [1e-3, 10] -> depth_metrics(pred, gt, eval_mask)
and then averages each metric over the 654 images (per-image, then mean).
"""

import torch


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    """pred, gt: (H, W) depth in metres. mask: (H, W) bool (valid AND Eigen crop).

    Over the N masked pixels:
        abs_rel = mean( |pred - gt| / gt )
        rmse    = sqrt( mean( (pred - gt)^2 ) )
        delta1  = fraction with max(pred/gt, gt/pred) < 1.25     (STRICT <)

    Returns {"abs_rel": float, "rmse": float, "delta1": float}  (Python floats).
    """

    pred_valid = pred[mask]
    gt_valid = gt[mask]

    abs_rel = torch.mean(torch.abs(pred_valid - gt_valid) / gt_valid)

    rmse = torch.sqrt(torch.mean(torch.pow(pred_valid-gt_valid, 2)))

    ratio_pred_gt = pred_valid / gt_valid

    ratio_gt_pred = gt_valid / pred_valid

    max_ratio = torch.max(ratio_gt_pred, ratio_pred_gt)

    delta1 = torch.mean((max_ratio < 1.25).float())

    # .item(): 0-dim tensor -> plain Python float (JSON-serialisable, no GPU/graph ref)
    return {"abs_rel": abs_rel.item(), "rmse": rmse.item(), "delta1": delta1.item()}
