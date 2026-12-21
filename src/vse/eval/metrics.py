"""Hız hatası metrikleri ve iz <-> yer gerçekliği eşleştirmesi.

Eşleştirme: XML aracının plaka merkezi, plakanın ilk göründüğü karede (iframe) bir iz kutusunun
içindeyse araç o ize atanır; birden çok aday varsa en küçük kutu (plakayı en sıkı saran) seçilir.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vse.io.ground_truth import GTVehicle
from vse.speed.estimator import TrackHistory

US_BAND = (-3.0, 2.0)  # ABD standardı: ölçüm hatası [-3, +2] km/h (Luvizon vd. 2017 ile aynı ölçüt)


@dataclass(frozen=True)
class TrackObs:
    frame: np.ndarray  # (M,)
    xyxy: np.ndarray  # (M, 4)


def load_tracks_csv(path: str | Path) -> dict[int, TrackObs]:
    rows: dict[int, list] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[int(r["track_id"])].append(
                (int(r["frame"]), float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]))
            )
    out = {}
    for tid, rs in rows.items():
        a = np.array(sorted(rs))
        out[tid] = TrackObs(frame=a[:, 0].astype(int), xyxy=a[:, 1:5])
    return out


def match_gt_to_tracks(vehicles: list[GTVehicle], tracks: dict[int, TrackObs]) -> dict[int, int]:
    """GT dizin -> iz ID eşlemesi (eşleşmeyenler yok)."""
    by_frame: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    wanted = {v.iframe for v in vehicles}
    for tid, ob in tracks.items():
        for f, b in zip(ob.frame.tolist(), ob.xyxy):
            if f in wanted:
                by_frame[f].append((tid, b))
    out = {}
    for i, v in enumerate(vehicles):
        px, py = v.plate_center
        cands = [((b[2] - b[0]) * (b[3] - b[1]), tid) for tid, b in by_frame.get(v.iframe, [])
                 if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
        if cands:
            out[i] = min(cands)[1]
    return out


def history_from_obs(ob: TrackObs, fps: float, cal, image_size, margin: float,
                     point: str = "bottom_center") -> TrackHistory:
    """Önbelleğe alınmış iz gözlemlerinden TrackHistory (çevrim dışı değerlendirme için).

    point: izlenen referans noktası — "bottom_center" (yer temas yaklaşımı, varsayılan) ya da
    "center" (kutu merkezi; ablasyon için: yerden yüksek nokta, yer düzlemi varsayımını bozar).
    """
    from vse.speed.estimator import border_ok

    cx = (ob.xyxy[:, 0] + ob.xyxy[:, 2]) / 2
    if point == "bottom_center":
        bc = np.stack([cx, ob.xyxy[:, 3]], axis=1)
    elif point == "center":
        bc = np.stack([cx, (ob.xyxy[:, 1] + ob.xyxy[:, 3]) / 2], axis=1)
    else:
        raise ValueError(f"bilinmeyen nokta: {point}")
    ok = border_ok(ob.xyxy, image_size, margin)
    lanes = cal.lane_of(bc)
    meas = cal.in_measure(bc, lanes)
    h = TrackHistory()
    for k in range(len(ob.frame)):
        h.add(int(ob.frame[k]), ob.frame[k] / fps, (float(bc[k, 0]), float(bc[k, 1])), bool(ok[k]),
              int(lanes[k]), bool(meas[k]))
    return h


def speed_metrics(err: np.ndarray, band: tuple[float, float] = US_BAND) -> dict[str, float]:
    """err = tahmin - gerçek (km/h)."""
    err = np.asarray(err, np.float64)
    err = err[np.isfinite(err)]
    if len(err) == 0:
        return {"n": 0}
    lo, hi = band
    return {
        "n": len(err),
        "in_band_pct": float(100 * np.mean((err >= lo) & (err <= hi))),
        "mean": float(err.mean()),
        "std": float(err.std(ddof=1)) if len(err) > 1 else 0.0,
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "min": float(err.min()),
        "max": float(err.max()),
    }
