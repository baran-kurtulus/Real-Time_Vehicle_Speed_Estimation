"""İhlal tespitini radar hızlarıyla değerlendirir (evaluate_speed.py --save çıktısından).

Önce:
    .venv\\Scripts\\python.exe tools\\evaluate_speed.py --sets Set05 --save experiments\\speed\\Set05_final.csv
Sonra:
    .venv\\Scripts\\python.exe tools\\evaluate_violations.py experiments\\speed\\Set05_final.csv --plot experiments\\violations\\pr_Set05.png

Sahadaki gerçek limit 60 km/h ile çok az ihlalci olduğundan (Set05'te 9) limit 40-60 arasında taranır;
ayrıca varsayımsal 50 km/h limitinde tolerans taraması yapılır.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from vse.eval.violation_metrics import confusion
from vse.violations.engine import ViolationConfig


def load(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gt = np.array([float(r["gt"]) for r in rows])
    est = np.array([float(r["est"]) if r["est"] not in ("", "nan") else np.nan for r in rows])
    return rows, gt, est


def line(label: str, c: dict) -> str:
    def f(x):
        return "  -  " if not np.isfinite(x) else f"{100 * x:5.1f}"
    return (f"{label:>14s} | gerçek ihlal {c['positives']:4d} | TP {c['tp']:4d} FP {c['fp']:3d} FN {c['fn']:3d} | "
            f"kesinlik %{f(c['precision'])} duyarlılık %{f(c['recall'])} F1 %{f(c['f1'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", type=Path, help="evaluate_speed.py --save CSV'leri")
    ap.add_argument("--limits", nargs="+", type=float, default=[40, 45, 50, 55, 60])
    ap.add_argument("--main-limit", type=float, default=50.0)
    ap.add_argument("--tolerances", nargs="+", type=float, default=[0, 1, 2, 3, 5, 7])
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()

    for path in args.results:
        _rows, gt, est = load(path)
        cov = 100 * np.isfinite(est).mean()
        print(f"=== {path.name}: {len(gt)} radar aracı, kapsam %{cov:.1f} ===")
        print("-- limit taraması (tolerans 0) --")
        for L in args.limits:
            print(line(f"limit {L:g}", confusion(gt, est, ViolationConfig(limit_kmh=L))))
        print(f"-- tolerans taraması (limit {args.main_limit:g}) --")
        for tol in args.tolerances:
            c = confusion(gt, est, ViolationConfig(limit_kmh=args.main_limit, tolerance_kmh=tol))
            print(line(f"+{tol:g} km/h", c))
        # sınır yakını hatalar
        L = args.main_limit
        cfg = ViolationConfig(limit_kmh=L)
        wrong = [(g, e) for g, e in zip(gt, est) if (g > L) != (np.isfinite(e) and e > cfg.threshold())]
        if wrong:
            d = np.array([abs(g - L) for g, _ in wrong])
            print(f"-- limit {L:g}'de hatalı kararlar: {len(wrong)}; gerçek hızın limite uzaklığı medyan {np.median(d):.2f}, "
                  f"en fazla {d.max():.2f} km/h; ölçülemeyen ihlalci {sum(1 for g, e in wrong if not np.isfinite(e))}")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        lims = np.arange(40, 60.5, 0.5)
        for path in args.results:
            _, gt, est = load(path)
            cs = [confusion(gt, est, ViolationConfig(limit_kmh=L)) for L in lims]
            name = path.stem.split("_")[0]
            axes[0].plot(lims, [100 * c["precision"] for c in cs], label=f"{name} kesinlik")
            axes[0].plot(lims, [100 * c["recall"] for c in cs], "--", label=f"{name} duyarlılık")
            tols = np.arange(0, 7.5, 0.5)
            ct = [confusion(gt, est, ViolationConfig(limit_kmh=args.main_limit, tolerance_kmh=t)) for t in tols]
            axes[1].plot([100 * c["recall"] for c in ct], [100 * c["precision"] for c in ct], marker=".", label=name)
        axes[0].set_xlabel("Hız limiti (km/h)")
        axes[0].set_ylabel("%")
        axes[0].set_title("Limit taraması (tolerans 0)")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel("Duyarlılık (%)")
        axes[1].set_ylabel("Kesinlik (%)")
        axes[1].set_title(f"Tolerans 0-7 km/h, limit {args.main_limit:g}")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        print(f"grafik: {args.plot}")


if __name__ == "__main__":
    main()
