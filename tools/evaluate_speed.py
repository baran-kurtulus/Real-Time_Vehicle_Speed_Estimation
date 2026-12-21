"""Hız tahminini radar yer gerçekliğiyle değerlendirir (önbellekteki iz CSV'lerinden, GPU gerekmez).

Önce izleri üretin:
    .venv\\Scripts\\python.exe tools\\track_demo.py Datas\\Set04_video01.h264 --frames 99999999 --no-video
Sonra:
    .venv\\Scripts\\python.exe tools\\evaluate_speed.py --sets Set04 --method regression savgol --zone all measure
    .venv\\Scripts\\python.exe tools\\evaluate_speed.py --sets Set05 --save experiments\\speed\\Set05.csv

Kapsam (coverage) = hız tahmini üretilebilen radar araçları / tüm radar araçları.
Hata metrikleri yalnız tahmin üretilen araçlar üzerinden hesaplanır (Luvizon vd. da geçerli araçlar üzerinden raporlar).
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import yaml

from vse.calibration.homography import CameraCalibration
from vse.eval.metrics import history_from_obs, load_tracks_csv, match_gt_to_tracks, speed_metrics
from vse.io.ground_truth import load_ground_truth
from vse.speed.estimator import SpeedConfig, estimate_from_history

ROOT = Path(__file__).resolve().parents[1]


def fmt(m: dict) -> str:
    if not m.get("n"):
        return "n=0"
    return (f"n={m['n']:4d}  [-3,+2] %{m['in_band_pct']:5.1f}  ort {m['mean']:+5.2f}  std {m['std']:4.2f}  "
            f"MAE {m['mae']:4.2f}  RMSE {m['rmse']:4.2f}  min {m['min']:+6.2f}  max {m['max']:+6.2f}")


def evaluate(stem: str, tracker: str, cfg: SpeedConfig, cal: CameraCalibration, fps: float, cache: dict):
    if stem not in cache:
        gt = load_ground_truth(ROOT / "Datas" / f"{stem}_video01.xml")
        tracks = load_tracks_csv(ROOT / "experiments" / "tracking" / f"{stem}_{tracker}_tracks.csv")
        last = max(int(o.frame.max()) for o in tracks.values())
        vehicles = [v for v in gt.with_speed if v.iframe + 40 <= last]
        match = match_gt_to_tracks(vehicles, tracks)
        cache[stem] = (vehicles, tracks, match, {})
    vehicles, tracks, match, hist_cache = cache[stem]
    rows = []
    for i, v in enumerate(vehicles):
        tid = match.get(i)
        r = None
        if tid is not None:
            key = (tid, cfg.border_margin_px)
            if key not in hist_cache:
                hist_cache[key] = history_from_obs(tracks[tid], fps, cal, cal.image_size, cfg.border_margin_px)
            r = estimate_from_history(hist_cache[key], cal, cfg)
        rows.append({
            "set": stem, "iframe": v.iframe, "lane_gt": v.lane, "moto": v.moto, "sema": v.sema,
            "gt": v.speed, "track_id": tid, "est": r.speed_kmh if r else np.nan,
            "lane_est": r.lane if r else -1, "n_points": r.n_points if r else 0,
            "span_s": round(r.span_s, 3) if r else 0.0,
        })
    return rows


def summarize(rows: list[dict], label: str, groups: bool) -> dict:
    est = np.array([r["est"] for r in rows], float)
    gt = np.array([r["gt"] for r in rows], float)
    ok = np.isfinite(est)
    m = speed_metrics(est[ok] - gt[ok])
    cov = 100 * ok.mean() if len(ok) else 0.0
    print(f"{label:38s} kapsam %{cov:5.1f} | {fmt(m)}")
    if groups and ok.any():
        def g(name, mask):
            mm = speed_metrics(est[ok & mask] - gt[ok & mask])
            print(f"    {name:34s} kapsam %{100 * (ok & mask).sum() / max(mask.sum(), 1):5.1f} | {fmt(mm)}")
        for ln in (1, 2, 3):
            lm = np.array([r["lane_gt"] == ln for r in rows])
            g(f"şerit {ln}", lm)
            if (ok & lm).any():
                print(f"        gt/tahmin oranı medyan {np.median(gt[ok & lm] / est[ok & lm]):.4f}")
        g("motosiklet", np.array([r["moto"] for r in rows]))
        g("trafik ışığı (sema)", np.array([r["sema"] for r in rows]))
        g("sema hariç, moto hariç", np.array([not r["sema"] and not r["moto"] for r in rows]))
        wrong_lane = sum(1 for r in rows if np.isfinite(r["est"]) and r["lane_est"] != r["lane_gt"])
        print(f"    şerit ataması GT'den farklı: {wrong_lane}")
        ratio = gt[ok] / est[ok]
        print(f"    gt/tahmin oranı medyan {np.median(ratio):.4f} (önerilen scale çarpanı)")
    m["coverage_pct"] = cov
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["Set04"])
    ap.add_argument("--tracker", default="botsort_static")
    ap.add_argument("--method", nargs="+", default=None)
    ap.add_argument("--zone", nargs="+", default=None)
    ap.add_argument("--margin", nargs="+", type=float, default=None)
    ap.add_argument("--min-points", nargs="+", type=int, default=None)
    ap.add_argument("--scale", type=float, default=None, help="varsayılan: config/default.yaml speed.scale")
    ap.add_argument("--lane-scale", nargs=3, type=float, default=None, metavar=("S1", "S2", "S3"),
                    help="şerit başına çarpan; varsayılan: config speed.lane_scale (1 1 1: kapalı)")
    ap.add_argument("--no-groups", action="store_true")
    ap.add_argument("--save", type=Path, default=None, help="araç bazlı sonuçları CSV'ye yaz (ilk yapılandırma)")
    args = ap.parse_args()

    conf = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    fps = conf["video"]["fps"]
    scale = args.scale if args.scale is not None else conf.get("speed", {}).get("scale", 1.0)
    ls = args.lane_scale if args.lane_scale is not None else conf.get("speed", {}).get("lane_scale")
    lane_scale = dict(zip((1, 2, 3), ls)) if isinstance(ls, list) else ls
    print(f"scale={scale} lane_scale={lane_scale}")
    cal = CameraCalibration.load(ROOT / conf.get("calibration", "config/cameras/utfpr.yaml"))
    sp = conf.get("speed", {})
    args.method = args.method or [sp.get("method", "regression")]
    args.zone = args.zone or [sp.get("zone", "all")]
    args.margin = args.margin or [float(sp.get("border_margin_px", 8))]
    args.min_points = args.min_points or [int(sp.get("min_points", 8))]
    cache: dict = {}
    combos = list(itertools.product(args.method, args.zone, args.margin, args.min_points))
    saved = False
    for stem in args.sets:
        print(f"=== {stem} ({args.tracker}) ===")
        for method, zone, margin, mp in combos:
            cfg = SpeedConfig(method=method, zone=zone, border_margin_px=margin, min_points=mp, scale=scale,
                              lane_scale=lane_scale)
            rows = evaluate(stem, args.tracker, cfg, cal, fps, cache)
            summarize(rows, f"{method}/{zone}/m{margin:g}/p{mp}", groups=not args.no_groups and len(combos) == 1)
            if args.save and not saved:
                args.save.parent.mkdir(parents=True, exist_ok=True)
                with open(args.save, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                saved = True


if __name__ == "__main__":
    main()
