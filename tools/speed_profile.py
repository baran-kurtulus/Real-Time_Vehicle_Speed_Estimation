"""Konuma bağlı hız sapması: yerel hız / radar hızı oranını görüntü y'sine göre gruplar.

Amaç: tüm izde doğru, bölgelerde sapmalı sonuç veren tahminin nedenini ayırmak:
  * oran tüm araçlarda aynı konumda aynı yöne sapıyorsa -> kalibrasyon (homografi ölçeği) etkisi,
  * oran aracın hızına/trafik ışığına bağlıysa -> gerçek hız değişimi (yavaşlama/hızlanma).

Kullanım:
    .venv\\Scripts\\python.exe tools\\speed_profile.py --sets Set04 [--plot experiments\\speed\\profile_Set04.png]
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import yaml

from vse.calibration.homography import CameraCalibration
from vse.eval.metrics import history_from_obs, load_tracks_csv, match_gt_to_tracks
from vse.io.ground_truth import load_ground_truth
from vse.speed.estimator import fit_speed

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["Set04"])
    ap.add_argument("--tracker", default="botsort_static")
    ap.add_argument("--win", type=int, default=9, help="yerel hız penceresi (kare)")
    ap.add_argument("--bin", type=int, default=100, help="y kutu genişliği (piksel)")
    ap.add_argument("--plot", type=Path, default=None)
    args = ap.parse_args()

    conf = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    fps = conf["video"]["fps"]
    cal = CameraCalibration.load(ROOT / conf["calibration"])
    margin = conf["speed"]["border_margin_px"]

    recs = []  # (set, lane, sema, gt, y_merkez, oran)
    for stem in args.sets:
        gt = load_ground_truth(ROOT / "Datas" / f"{stem}_video01.xml")
        tracks = load_tracks_csv(ROOT / "experiments" / "tracking" / f"{stem}_{args.tracker}_tracks.csv")
        vehicles = [v for v in gt.with_speed if not v.moto]
        for i, tid in match_gt_to_tracks(vehicles, tracks).items():
            v = vehicles[i]
            h = history_from_obs(tracks[tid], fps, cal, cal.image_size, margin)
            sel = np.asarray(h.valid) & (np.asarray(h.lane) == v.lane)
            if sel.sum() < args.win:
                continue
            t = np.asarray(h.t)[sel]
            px = np.asarray(h.px)[sel]
            xy = cal.lane(v.lane).to_world(px)
            for k in range(0, len(t) - args.win + 1, max(args.win // 2, 1)):
                s = slice(k, k + args.win)
                if t[s][-1] - t[s][0] > 1.5 * args.win / fps:  # boşluklu pencere
                    continue
                sp, _ = fit_speed(t[s], xy[s], "regression", None)
                recs.append((stem, v.lane, v.sema, v.speed, float(px[s, 1].mean()), sp * 3.6 / v.speed))
    if not recs:
        raise SystemExit("kayıt yok")
    lane = np.array([r[1] for r in recs])
    sema = np.array([r[2] for r in recs])
    gtv = np.array([r[3] for r in recs])
    y = np.array([r[4] for r in recs])
    ratio = np.array([r[5] for r in recs])
    bins = np.arange(0, 1080 + args.bin, args.bin)

    def row(mask, name):
        cells = []
        for lo, hi in itertools.pairwise(bins):
            m = mask & (y >= lo) & (y < hi)
            cells.append(f"{np.median(ratio[m]):5.3f}" if m.sum() >= 20 else "  -  ")
        print(f"{name:22s} " + " ".join(cells))

    print(f"{'y kutusu (px)':22s} " + " ".join(f"{lo:5d}" for lo in bins[:-1]))
    allm = ~sema
    row(allm, "tümü (sema hariç)")
    for ln in (1, 2, 3):
        row(allm & (lane == ln), f"şerit {ln}")
    row(allm & (gtv < 35), "yavaş (<35 km/h)")
    row(allm & (gtv >= 45), "hızlı (>=45 km/h)")
    row(sema, "trafik ışığı (sema)")
    print(f"pencere sayısı: {len(recs)}  (oran = yerel tahmin / radar)")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        centers = (bins[:-1] + bins[1:]) / 2
        for ln in (1, 2, 3):
            m = allm & (lane == ln)
            med = [np.median(ratio[m & (y >= lo) & (y < hi)]) if (m & (y >= lo) & (y < hi)).sum() >= 20 else np.nan
                   for lo, hi in itertools.pairwise(bins)]
            ax.plot(centers, med, marker="o", label=f"Şerit {ln}")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_xlabel("Görüntüde y (piksel, 0 = üst)")
        ax.set_ylabel("Yerel hız / radar hızı (medyan)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=150)
        print(f"grafik: {args.plot}")


if __name__ == "__main__":
    main()
