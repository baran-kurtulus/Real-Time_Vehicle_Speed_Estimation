"""Rapor grafikleri ve güven aralıkları (evaluate_speed.py --save çıktısından).

Kullanım:
    .venv\\Scripts\\python.exe tools\\plot_results.py experiments\\speed\\Set05_final.csv --out experiments\\figures

Üretilenler: Bland-Altman, tahmin-radar saçılımı, hata histogramı; ayrıca bootstrap %95 güven aralıkları.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vse.eval.metrics import US_BAND, speed_metrics


def bootstrap_ci(err: np.ndarray, key: str, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [speed_metrics(rng.choice(err, len(err), replace=True))[key] for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--out", type=Path, default=Path("experiments/figures"))
    args = ap.parse_args()
    with open(args.results, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = np.array([float(r["gt"]) for r in rows])
    est = np.array([float(r["est"]) if r["est"] not in ("", "nan") else np.nan for r in rows])
    lane = np.array([int(r["lane_gt"]) for r in rows])
    ok = np.isfinite(est)
    gt, est, lane = gt[ok], est[ok], lane[ok]
    err = est - gt
    name = args.results.stem.split("_")[0]
    m = speed_metrics(err)
    print(f"{name}: n={m['n']}")
    for key, label in (("in_band_pct", "[-3,+2] %"), ("mean", "ortalama"), ("std", "std"), ("mae", "MAE"), ("rmse", "RMSE")):
        lo, hi = bootstrap_ci(err, key)
        print(f"  {label:10s} {m[key]:7.2f}  %95 GA [{lo:.2f}, {hi:.2f}]")
    args.out.mkdir(parents=True, exist_ok=True)
    colors = {1: "tab:blue", 2: "tab:orange", 3: "tab:green"}

    # Bland-Altman
    fig, ax = plt.subplots(figsize=(6.5, 4))
    avg = (gt + est) / 2
    for ln in (1, 2, 3):
        s = lane == ln
        ax.scatter(avg[s], err[s], s=8, alpha=0.6, color=colors[ln], label=f"Şerit {ln}")
    md, sd = err.mean(), err.std(ddof=1)
    ax.axhline(md, color="k", lw=1, label=f"ortalama {md:+.2f}")
    for k in (-1.96, 1.96):
        ax.axhline(md + k * sd, color="k", ls="--", lw=0.8)
    ax.axhspan(*US_BAND, color="tab:green", alpha=0.08, label="[-3, +2] km/h")
    ax.set_xlabel("(Tahmin + Radar) / 2 (km/h)")
    ax.set_ylabel("Tahmin - Radar (km/h)")
    ax.set_title(f"Bland-Altman ({name}, n={len(err)}; ±1,96σ = ±{1.96 * sd:.2f})")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / f"bland_altman_{name}.png", dpi=200)

    # Saçılım
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for ln in (1, 2, 3):
        s = lane == ln
        ax.scatter(gt[s], est[s], s=8, alpha=0.6, color=colors[ln], label=f"Şerit {ln}")
    lim = [min(gt.min(), est.min()) - 2, max(gt.max(), est.max()) + 2]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Radar hızı (km/h)")
    ax.set_ylabel("Tahmin (km/h)")
    ax.set_title(f"{name}: tahmin ve radar")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / f"scatter_{name}.png", dpi=200)

    # Hata histogramı
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(err, bins=np.arange(-6, 9.25, 0.25), color="tab:gray")
    ax.axvspan(*US_BAND, color="tab:green", alpha=0.15, label=f"[-3,+2]: %{m['in_band_pct']:.1f}")
    ax.set_xlabel("Tahmin - Radar (km/h)")
    ax.set_ylabel("Araç sayısı")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / f"error_hist_{name}.png", dpi=200)
    print(f"grafikler: {args.out}")


if __name__ == "__main__":
    main()
