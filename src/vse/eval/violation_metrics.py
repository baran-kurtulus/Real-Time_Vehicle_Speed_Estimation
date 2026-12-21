"""İhlal tespiti değerlendirmesi: radar hızı > limit = gerçek ihlal.

Tahmin üretilemeyen (eşleşmeyen / ölçülemeyen) araçlar "ihlal yok" kararı almış sayılır;
yani gerçek ihlalciyse kaçırılmış (FN) olur. Böylece kapsam kaybı geri çağırmaya yansır.
"""

from __future__ import annotations

import numpy as np

from vse.violations.engine import ViolationConfig, is_violation


def confusion(gt_kmh: np.ndarray, est_kmh: np.ndarray, cfg: ViolationConfig, lanes: np.ndarray | None = None) -> dict:
    gt_kmh = np.asarray(gt_kmh, float)
    est_kmh = np.asarray(est_kmh, float)
    lanes = np.full(len(gt_kmh), None) if lanes is None else np.asarray(lanes)
    truth = np.array([g > cfg.limit(ln) for g, ln in zip(gt_kmh, lanes)], bool)
    pred = np.array([np.isfinite(e) and is_violation(e, cfg, ln) for e, ln in zip(est_kmh, lanes)], bool)
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else (0.0 if tp + fp + fn else float("nan"))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "positives": int(truth.sum()),
            "precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / max(len(truth), 1)}
