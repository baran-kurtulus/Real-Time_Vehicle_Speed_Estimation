"""Ablasyon deneyleri (önbellekteki iz CSV'lerinden; GPU gerekmez).

Adil karşılaştırma protokolü: her varyant için düzeltme çarpanı YALNIZ Set04'te yeniden belirlenir
(şerit başına ya da genel medyan gt/tahmin), aynı çarpan Set05'e uygulanır. Set05 hiçbir ayarda kullanılmaz.

Çalışmalar (--study):
  yontem    : hız yöntemi x ölçüm bölgesi
  duzeltme  : düzeltme yok / genel / şerit başına
  nokta     : referans noktası (alt-orta / merkez)
  fps       : kare atlatarak düşük FPS benzetimi (30 / 15 / 10 / 6 FPS)
  parametre : kenar payı ve en az nokta sayısı
  izleyici  : BoT-SORT / ByteTrack / OC-SORT (ilgili iz CSV'leri gerekir)
  imgsz     : çıkarım boyutu 960 / 640 (ilgili iz CSV'leri gerekir)
  model     : YOLO11 n / s / m (ilgili iz CSV'leri gerekir)

Kullanım:
    .venv\\Scripts\\python.exe tools\\ablation.py --study yontem duzeltme nokta fps parametre
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from vse.calibration.homography import CameraCalibration
from vse.eval.metrics import (
    TrackObs,
    history_from_obs,
    load_tracks_csv,
    match_gt_to_tracks,
    speed_metrics,
)
from vse.io.ground_truth import load_ground_truth
from vse.speed.estimator import SpeedConfig, estimate_from_history

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "ablation"
SETS = ("Set04", "Set05")


@dataclass(frozen=True)
class Variant:
    name: str
    tracker: str = "botsort_static"
    method: str = "regression"
    zone: str = "measure"
    point: str = "bottom_center"
    subsample: int = 1
    correction: str = "lane"  # none | global | lane
    margin: float = 8.0
    min_points: int = 8


class Data:
    def __init__(self, cal: CameraCalibration, fps: float):
        self.cal, self.fps = cal, fps
        self._cache: dict = {}
        self._hist: dict = {}

    def get(self, stem: str, tracker: str):
        key = (stem, tracker)
        if key not in self._cache:
            path = ROOT / "experiments" / "tracking" / f"{stem}_{tracker}_tracks.csv"
            if not path.exists():
                return None
            gt = load_ground_truth(ROOT / "Datas" / f"{stem}_video01.xml")
            tracks = load_tracks_csv(path)
            last = max(int(o.frame.max()) for o in tracks.values())
            if gt.total_frames and last < 0.95 * gt.total_frames:
                print(f"  [uyarı] {path.name} videonun yalnız {last + 1}/{gt.total_frames} karesini kapsıyor; atlanıyor")
                self._cache[key] = None
                return None
            vehicles = [v for v in gt.with_speed if v.iframe + 40 <= last]
            all_match = match_gt_to_tracks(gt.vehicles, tracks)
            shared = len(all_match) - len(set(all_match.values()))
            self._cache[key] = (vehicles, tracks, match_gt_to_tracks(vehicles, tracks),
                                {"match_pct": 100 * len(all_match) / len(gt.vehicles), "shared_ids": shared,
                                 "n_tracks": len(tracks)})
        return self._cache[key]

    def history(self, stem, tracker, tid, ob: TrackObs, v: Variant):
        key = (stem, tracker, tid, v.point, v.subsample, v.margin)
        if key not in self._hist:
            if v.subsample > 1:
                keep = ob.frame % v.subsample == 0
                ob = TrackObs(ob.frame[keep], ob.xyxy[keep])
            self._hist[key] = history_from_obs(ob, self.fps, self.cal, self.cal.image_size, v.margin, v.point)
        return self._hist[key]


def raw_estimates(data: Data, stem: str, v: Variant):
    d = data.get(stem, v.tracker)
    if d is None:
        return None
    vehicles, tracks, match, info = d
    cfg = SpeedConfig(method=v.method, zone=v.zone, border_margin_px=v.margin, min_points=v.min_points)
    gt, est, lane = [], [], []
    for i, veh in enumerate(vehicles):
        tid = match.get(i)
        r = None
        if tid is not None and len(tracks[tid].frame):
            r = estimate_from_history(data.history(stem, v.tracker, tid, tracks[tid], v), data.cal, cfg)
        gt.append(veh.speed)
        est.append(r.speed_kmh if r else np.nan)
        lane.append(r.lane if r else veh.lane)
    return np.array(gt), np.array(est), np.array(lane), info


def fit_correction(gt, est, lane, kind: str) -> dict[int, float]:
    ok = np.isfinite(est) & (est > 0)
    if kind == "none":
        return {1: 1.0, 2: 1.0, 3: 1.0}
    if kind == "global":
        g = float(np.median(gt[ok] / est[ok]))
        return {1: g, 2: g, 3: g}
    return {ln: float(np.median(gt[ok & (lane == ln)] / est[ok & (lane == ln)])) for ln in (1, 2, 3)}


def run_variant(data: Data, v: Variant) -> dict | None:
    r04 = raw_estimates(data, "Set04", v)
    r05 = raw_estimates(data, "Set05", v)
    if r04 is None or r05 is None:
        print(f"  [atlandı] {v.name}: iz CSV'si yok ({v.tracker})")
        return None
    corr = fit_correction(*r04[:3], v.correction)
    row = {"variant": v.name, "corr": " ".join(f"{corr[k]:.3f}" for k in (1, 2, 3))}
    for stem, (gt, est, lane, info) in zip(SETS, (r04, r05)):
        f = np.array([corr.get(int(ln), 1.0) for ln in lane])
        e = est * f
        m = speed_metrics(e - gt)
        tag = stem[-2:]
        row.update({f"cov{tag}": 100 * np.isfinite(e).mean(), f"band{tag}": m.get("in_band_pct", np.nan),
                    f"mean{tag}": m.get("mean", np.nan), f"std{tag}": m.get("std", np.nan),
                    f"mae{tag}": m.get("mae", np.nan), f"match{tag}": info["match_pct"],
                    f"shared{tag}": info["shared_ids"]})
    return row


STUDIES: dict[str, list[Variant]] = {
    "yontem": [Variant(f"{m}/{z}", method=m, zone=z)
               for z in ("measure", "all") for m in ("regression", "savgol", "endpoints", "median_diff")],
    "duzeltme": [Variant(f"{c}/{z}", correction=c, zone=z) for z in ("measure", "all") for c in ("none", "global", "lane")],
    "nokta": [Variant(f"{p}/{c}", point=p, correction=c) for p in ("bottom_center", "center") for c in ("none", "lane")],
    "fps": [Variant(f"{30.15 / k:.1f} FPS", subsample=k, min_points=max(3, 8 // k)) for k in (1, 2, 3, 5)],
    "parametre": [Variant(f"kenar {m:g} px", margin=m) for m in (0, 8, 30)]
    + [Variant(f"en az {p} nokta", min_points=p) for p in (4, 8, 12, 16)],
    "izleyici": [Variant(t, tracker=t) for t in ("botsort_static", "bytetrack", "ocsort")],
    "imgsz": [Variant(f"imgsz {s}", tracker=t) for s, t in ((960, "botsort_static"), (640, "botsort_static_i640"))],
    "model": [Variant(f"YOLO11{k}", tracker=t) for k, t in
              (("n", "botsort_static_yolo11n"), ("s", "botsort_static"), ("m", "botsort_static_yolo11m"))],
}

COLS = [("variant", "Varyant", "{}"), ("corr", "Çarpan (ş1 ş2 ş3)", "{}"),
        ("cov04", "Kapsam04 %", "{:.1f}"), ("band04", "[-3,+2]04 %", "{:.1f}"),
        ("cov05", "Kapsam05 %", "{:.1f}"), ("band05", "[-3,+2]05 %", "{:.1f}"), ("mean05", "Ort05", "{:+.2f}"),
        ("std05", "Std05", "{:.2f}"), ("mae05", "MAE05", "{:.2f}")]
EXTRA = {"izleyici": [("match05", "Eşleşme05 %", "{:.1f}"), ("shared05", "Ortak ID05", "{}")],
         "imgsz": [("match05", "Eşleşme05 %", "{:.1f}")],
         "model": [("match05", "Eşleşme05 %", "{:.1f}"), ("shared05", "Ortak ID05", "{}")]}


def to_markdown(rows: list[dict], study: str) -> str:
    cols = COLS + EXTRA.get(study, [])
    out = ["| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt.format(r[k]) for k, _, fmt in cols) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", nargs="+", default=["yontem", "duzeltme", "nokta", "fps", "parametre"],
                    choices=list(STUDIES))
    args = ap.parse_args()
    conf = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    data = Data(CameraCalibration.load(ROOT / conf["calibration"]), conf["video"]["fps"])
    OUT.mkdir(parents=True, exist_ok=True)
    for study in args.study:
        rows = [r for v in STUDIES[study] if (r := run_variant(data, v)) is not None]
        if not rows:
            continue
        md = to_markdown(rows, study)
        print(f"\n## {study}\n{md}")
        (OUT / f"{study}.md").write_text(f"## {study}\n\n{md}\n", encoding="utf-8")
        with open(OUT / f"{study}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
