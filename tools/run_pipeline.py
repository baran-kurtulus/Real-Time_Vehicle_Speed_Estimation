"""Uçtan uca gerçek zamanlı pipeline: tespit + takip + homografi + hız + ihlal; ekranda/videoda gösterim.

Kullanım:
    .venv\\Scripts\\python.exe tools\\run_pipeline.py Datas\\Set05_video01.h264 --frames 1800 --save experiments\\pipeline\\Set05.mp4
    .venv\\Scripts\\python.exe tools\\run_pipeline.py Datas\\Set04_video01.h264 --show --limit 50   (q ile çık)

Çıktılar:
  * isteğe bağlı açıklamalı video (--save) ve iz başına nihai hız CSV'si (<save>.csv),
  * ihlal kayıtları: SQLite (--db, varsayılan experiments/violations/events.db) ve kanıt kırpıntıları.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from vse.calibration.homography import CameraCalibration
from vse.config import speed_config, violation_config
from vse.io.video import VideoReader
from vse.speed.estimator import SpeedEstimator, border_ok
from vse.storage.events import EventStore
from vse.tracking.tracker import VehicleTracker
from vse.violations.engine import ViolationEngine

ROOT = Path(__file__).resolve().parents[1]
LANE_COLORS = {1: (255, 160, 0), 2: (0, 200, 255), 3: (180, 0, 255)}
RED = (0, 0, 255)


def build(conf: dict):
    det, trk = conf["detection"], conf["tracking"]
    tracker_name = trk["tracker"]
    if (ROOT / tracker_name).is_file():
        tracker_name = str(ROOT / tracker_name)
    tracker = VehicleTracker(ROOT / "models" / det["model"], tracker=tracker_name, conf=trk["conf"],
                             iou=det["iou"], classes=det["classes"], imgsz=det["imgsz"], device=det["device"])
    cal = CameraCalibration.load(ROOT / conf["calibration"])
    return tracker, cal, speed_config(conf["speed"])


def draw(img, cal, tracks, speeds, alerts, finals_recent, n_viol, vcfg, fps_now, idx):
    over = img.copy()
    for ln in cal.lanes:
        cv2.polylines(over, [ln.roi.astype(np.int32)], True, LANE_COLORS.get(ln.id, (255, 255, 255)), 2)
        if ln.measure is not None:
            cv2.polylines(over, [ln.measure.astype(np.int32)], True, RED, 1)
    img = cv2.addWeighted(over, 0.6, img, 0.4, 0)
    for tid, (x1, y1, x2, y2) in zip(tracks.ids.tolist(), tracks.xyxy.astype(int)):
        r = speeds.get(tid)
        alert = tid in alerts
        col = RED if alert else (LANE_COLORS.get(r.lane, (200, 200, 200)) if r else (160, 160, 160))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 6 if alert else 3)
        label = f"#{tid}" + (f" {r.speed_kmh:4.1f} km/h" if r else "") + (" IHLAL" if alert else "")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        y_txt = max(y1, th + 12)
        cv2.rectangle(img, (x1, y_txt - th - 12), (x1 + tw + 10, y_txt), col, -1)
        cv2.putText(img, label, (x1 + 5, y_txt - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255) if alert else (0, 0, 0), 3)
        cv2.circle(img, ((x1 + x2) // 2, y2), 7, col, -1)
    cv2.putText(img, f"kare {idx}  {fps_now:4.1f} FPS  limit {vcfg.limit_kmh:.0f} (esik {vcfg.threshold():.0f}) km/h"
                f"  ihlal {n_viol}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    for k, (tid, lane, v, viol) in enumerate(finals_recent[-5:][::-1]):
        cv2.putText(img, f"#{tid} serit {lane}: {v:4.1f} km/h" + ("  IHLAL" if viol else ""), (20, 100 + 45 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, RED if viol else (255, 255, 255), 3)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--save", type=Path, default=None, help="açıklamalı video yolu (.mp4)")
    ap.add_argument("--scale", type=float, default=0.5, help="kaydedilen/gösterilen video ölçeği")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--limit", type=float, default=None, help="hız limiti (km/h); varsayılan config")
    ap.add_argument("--tolerance", type=float, default=None, help="tolerans (km/h); varsayılan config")
    ap.add_argument("--db", type=Path, default=ROOT / "experiments" / "violations" / "events.db")
    ap.add_argument("--no-evidence", action="store_true", help="kanıt kırpıntısı kaydetme")
    ap.add_argument("--anonymize", action="store_true", help="kanıtta plaka bölgesini bulanıklaştır")
    args = ap.parse_args()

    conf = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    fps = conf["video"]["fps"]
    tracker, cal, cfg = build(conf)
    vcfg = violation_config(conf.get("violations", {}), args.limit, args.tolerance)
    est = SpeedEstimator(cal, cfg)
    engine = ViolationEngine(vcfg)
    source = args.video.stem
    store = EventStore(args.db, source, None if args.no_evidence else args.db.parent / "evidence", args.anonymize)

    writer = None
    finals: list[tuple[int, int, float, bool, float]] = []  # (iz, şerit, hız, ihlal, bitiş zamanı)
    crops: dict[int, np.ndarray] = {}  # iz başına son iyi kırpıntı (ölçüm bölgesindeyken)
    n_viol = 0
    t0 = time.perf_counter()
    t_prev, fps_now, n = t0, 0.0, 0
    last = None

    def close_tracks(now_t: float, frame: int):
        nonlocal n_viol
        for tid, r in est.pop_finished(now_t).items():
            v = engine.finalize(tid, r, now_t if np.isfinite(now_t) else frame / fps, frame)
            crop = crops.pop(tid, None)
            if r is not None:
                finals.append((tid, r.lane, r.speed_kmh, v is not None, now_t))
            if v is not None:
                n_viol += 1
                store.add(v, crop)

    for fr in VideoReader(args.video, fps, start=args.start, max_frames=args.frames):
        last = fr
        tracks = tracker.update(fr.image)
        speeds = est.update(fr.index, fr.t, tracks)
        alerts = engine.update_online(speeds)
        if len(tracks) and not args.no_evidence:
            ok = border_ok(tracks.xyxy, cal.image_size, cfg.border_margin_px)
            for i, tid in enumerate(tracks.ids.tolist()):
                h = est.history[tid]
                if ok[i] and (h.in_measure[-1] or tid not in crops):
                    x1, y1, x2, y2 = tracks.xyxy[i].astype(int)
                    crops[tid] = fr.image[max(y1, 0):y2, max(x1, 0):x2].copy()
        close_tracks(fr.t, fr.index)
        n += 1
        now = time.perf_counter()
        fps_now = 1 / max(now - t_prev, 1e-6) if n == 1 else 0.95 * fps_now + 0.05 / max(now - t_prev, 1e-6)
        t_prev = now
        if args.save or args.show:
            vis = draw(fr.image, cal, tracks, speeds, alerts, [(a, b, c, d) for a, b, c, d, _ in finals], n_viol,
                       vcfg, fps_now, fr.index)
            vis = cv2.resize(vis, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if args.show:
                cv2.imshow("vse", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    close_tracks(float("inf"), last.index if last else 0)
    elapsed = time.perf_counter() - t0
    store.close()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    print(f"{n} kare, {elapsed:.1f} s -> {n / elapsed:.1f} FPS; hız ölçülen iz {len(finals)}, "
          f"ihlal {n_viol} (limit {vcfg.limit_kmh:g}, eşik {vcfg.threshold():g} km/h) -> {args.db}")
    if args.save:
        out = args.save.with_suffix(".csv")
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["track_id", "lane", "speed_kmh", "violation", "t_end"])
            w.writerows((a, b, f"{c:.2f}", int(d), f"{e:.3f}") for a, b, c, d, e in finals)
        print(f"video: {args.save}\nhızlar: {out}")


if __name__ == "__main__":
    main()
