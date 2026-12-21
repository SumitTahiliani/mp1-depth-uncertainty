"""Uncertainty report from `mp1.ensemble --dump` files, using Sumit's mp1.uncertainty.

    # VAL: fits T per model and prints it
    uv run python -m mp1.uncertainty_report --npz outputs/s0_val.npz outputs/ens_val.npz \
        --names single ensemble --out outputs/uncertainty_val
    # TEST (later): reuse the VAL temperatures, never refit on test
    uv run python -m mp1.uncertainty_report --npz outputs/s0_test.npz outputs/ens_test.npz \
        --names single ensemble --temperature 2.4 2.1 --out outputs/uncertainty_test

Per model it reports (all POOLED over the sampled pixels):
  AbsRel of the sampled pixels  (≈ headline AbsRel; headline is a per-image mean)
  AUSE on AbsRel (raw + normalised) and on RMSE, plus AURG-style "gain vs random"
  T, coverage at ±1σ/±2σ and Gaussian NLL, BEFORE and AFTER temperature
  heavy-tail check: share of pixels with |z| > 5 before T
  per depth bin: AbsRel, coverage@1σ after T, AUSE(AbsRel)
  ensemble only: AUSE when ranking by aleatoric σ alone vs total σ (does disagreement help?)
         and a cross-check that YOUR ensemble_combine matches the torch dump.
Writes <out>.json and <out>.png (sparsification curves + coverage-vs-k).
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mp1.uncertainty import (FRACTIONS, ause, coverage, ensemble_combine, fit_temperature,
                             sparsification_curve)

BINS = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 10.0)]
GAUSS = {1: 0.683, 2: 0.954}


def gaussian_nll(r, sigma):
    """Same form as the training loss: 0.5 * (r^2/σ^2 + ln σ^2), pooled mean."""
    r, sigma = r.astype(np.float64), sigma.astype(np.float64)
    return float(np.mean(0.5 * ((r / sigma) ** 2 + np.log(sigma ** 2))))


def ause_block(err, sigma):
    """AUSE raw/normalised + 'random ranking' baseline gap (AURG-style)."""
    model = sparsification_curve(err, sigma)
    oracle = sparsification_curve(err, err)
    model_n = sparsification_curve(err, sigma, normalize=True)
    oracle_n = sparsification_curve(err, err, normalize=True)
    random_curve = np.full_like(model, err.mean())          # random ranking: flat line
    return {"ause": ause(model, oracle), "ause_norm": ause(model_n, oracle_n),
            "aurg": ause(random_curve, model),              # >0: better than random
            "_curves": (model, oracle)}


def analyse(d, T=None):
    r = d["r"].astype(np.float64)
    sig = np.sqrt(d["sig_ale"].astype(np.float64) ** 2 + d["sig_epi"].astype(np.float64) ** 2)
    gt = d["gt"].astype(np.float64)
    err = np.abs(np.exp(-r) - 1.0)                 # per-pixel AbsRel
    err_m = gt * err                               # |pred - gt| in metres
    fitted = T is None
    if fitted:
        T = fit_temperature(r, sig)
    sig_T = T * sig

    a = ause_block(err, sig)
    out = {
        "abs_rel_pooled": float(err.mean()),
        "ause_absrel": a["ause"], "ause_absrel_norm": a["ause_norm"], "aurg_absrel": a["aurg"],
        "ause_rmse": ause(sparsification_curve(err_m, sig, mode="rmse"),
                          sparsification_curve(err_m, err_m, mode="rmse")),
        "T": T, "T_fitted_here": fitted,
        "cov1_before": coverage(r, sig, 1), "cov2_before": coverage(r, sig, 2),
        "cov1_after": coverage(r, sig_T, 1), "cov2_after": coverage(r, sig_T, 2),
        "nll_before": gaussian_nll(r, sig), "nll_after": gaussian_nll(r, sig_T),
        "frac_abs_z_gt5": float(np.mean(np.abs(r / sig) > 5)),
        "median_sigma": float(np.median(sig)), "median_abs_r": float(np.median(np.abs(r))),
        "bins": {},
    }
    for lo, hi in BINS:
        m = (gt >= lo) & (gt < hi)
        out["bins"][f"{lo:g}-{hi:g}"] = {
            "frac": float(m.mean()), "abs_rel": float(err[m].mean()),
            "median_sigma": float(np.median(sig[m])),
            "cov1_after": coverage(r[m], sig_T[m], 1),
            "ause_absrel": ause_block(err[m], sig[m])["ause"]}

    if d["mus"].shape[0] > 1:
        # does member disagreement improve the RANKING? (aleatoric-only vs total sigma)
        out["ause_absrel_ale_only"] = ause_block(err, d["sig_ale"].astype(np.float64))["ause"]
        # cross-check YOUR ensemble_combine against the torch dump
        mu, var, ale, epi = ensemble_combine(d["mus"], d["sigmas"])
        out["check_combine_max_abs_diff"] = float(max(
            np.abs(np.sqrt(ale) - d["sig_ale"]).max(), np.abs(np.sqrt(epi) - d["sig_epi"]).max(),
            np.abs((np.log(gt) - mu) - r).max()))
        out["median_sig_epi_over_ale"] = float(np.median(d["sig_epi"] / d["sig_ale"]))
    return out, a["_curves"], (r, sig, sig_T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--temperature", nargs="+", type=float, default=None,
                    help="one T per model, fitted on VAL (use for test); omit to fit here")
    ap.add_argument("--out", default="outputs/uncertainty_val")
    args = ap.parse_args()
    Ts = args.temperature or [None] * len(args.npz)

    results, fig = {}, plt.figure(figsize=(12, 4.5))
    ax1, ax2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
    ks = np.linspace(0.1, 3.0, 30)
    for path, name, T in zip(args.npz, args.names, Ts):
        res, (curve, oracle), (r, sig, sig_T) = analyse(np.load(path), T)
        results[name] = res
        line, = ax1.plot(FRACTIONS, curve, label=f"{name} (AUSE {res['ause_absrel']:.4f})")
        ax1.plot(FRACTIONS, oracle, "--", color=line.get_color(), alpha=0.6,
                 label=f"{name} oracle")
        ax2.plot(ks, [coverage(r, sig, k) for k in ks], ":", color=line.get_color(),
                 label=f"{name} before T")
        ax2.plot(ks, [coverage(r, sig_T, k) for k in ks], color=line.get_color(),
                 label=f"{name} after T={res['T']:.2f}")

    from math import erf, sqrt
    ax2.plot(ks, [erf(k / sqrt(2)) for k in ks], "k--", label="ideal Gaussian")
    ax1.set(xlabel="fraction of pixels removed (most uncertain first)",
            ylabel="AbsRel of remaining", title="Sparsification")
    ax2.set(xlabel="k (interval ±kσ)", ylabel="observed coverage", title="Calibration")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=130)
    with open(args.out + ".json", "w") as f:
        json.dump(results, f, indent=2)

    for name, res in results.items():
        print(f"\n== {name} ==")
        for k, v in res.items():
            if k != "bins":
                print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
        print("  per bin:  frac  abs_rel  med_sigma  cov1_after  ause")
        for b, v in res["bins"].items():
            print(f"  {b:>6s}   {v['frac']:.3f}  {v['abs_rel']:.4f}   {v['median_sigma']:.4f}"
                  f"     {v['cov1_after']:.3f}    {v['ause_absrel']:.4f}")
    print(f"\nsaved {args.out}.json and {args.out}.png")


if __name__ == "__main__":
    main()
