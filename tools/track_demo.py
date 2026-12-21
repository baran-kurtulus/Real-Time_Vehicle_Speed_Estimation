"""Takip demosu: YOLO + izleyici ile iz ID'li video ve iz CSV'si üretir, XML ile kıyaslar.

Kullanım:
    .venv\\Scripts\\python.exe tools\\track_demo.py Datas\\Set04_video01.h264 --frames 1800
    .venv\\Scripts\\python.exe tools\\track_demo.py Datas\\Set05_video01.h264 --tracker botsort.yaml

Kıyas (MOT yer gerçekliği olmadığından vekil ölçüler):
  * eşleşme oranı : XML'deki aracın plaka merkezi, iframe karesinde bir iz kutusunun içinde mi?
  * birleşme      : aynı iz ID'sine düşen birden fazla XML aracı (ID karışması belirtisi)
  * sahipsiz iz   : >= min_len kare yaşamış ama hiçbir XML aracıyla eşleşmemiş iz
                    (parçalanma ya da yanlış pozitif belirtisi)
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import yaml

from vse.io.ground_truth import load_ground_truth
from vse.io.video import VideoReader
from vse.tracking.tracker import Tracks, VehicleTracker

ROOT = Path(__file__).resolve().parents[1]


def color_for(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid * 7919)
    return tuple(int(c) for c in rng.integers(64, 256, 3))


def draw(img: np.ndarray, tr: Tracks, trails: dict[int, deque], idx: int, fps_now: float) -> np.ndarray:
    for tid, (x1, y1, x2, y2), c in zip(tr.ids, tr.xyxy.astype(int), tr.conf):
        col = color_for(int(tid))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        cv2.putText(img, f"#{tid} {c:.2f}", (x1, max(y1 - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
        pts = np.array(trails[int(tid)], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, col, 3)
        cv2.circle(img, (int((x1 + x2) / 2), y2), 8, col, -1)
    cv2.putText(img, f"kare {idx}  aktif iz {len(tr)}  {fps_now:.0f} FPS", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", type=int, default=1800, help="işlenecek kare sayısı (~60 s)")
    ap.add_argument("--tracker", default=None, help="config'deki izleyiciyi geçersiz kılar")
    ap.add_argument("--model", default=None, help="config'deki modeli geçersiz kılar (models/ altında)")
    ap.add_argument("--imgsz", type=int, default=None, help="config'deki çıkarım boyutunu geçersiz kılar")
    ap.add_argument("--min-len", type=int, default=10)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--scale", type=float, default=0.5, help="çıktı videosu ölçeği")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "tracking")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    det, trk = cfg["detection"], cfg["tracking"]
    tracker_name = args.tracker or trk["tracker"]
    model = args.model or det["model"]
    imgsz = args.imgsz or det["imgsz"]
    if (ROOT / tracker_name).is_file():  # proje içi izleyici ayarı (ör. config/trackers/...)
        tracker_name = str(ROOT / tracker_name)
    fps = cfg["video"]["fps"]

    tracker = VehicleTracker(
        ROOT / "models" / model, tracker=tracker_name, conf=trk["conf"], iou=det["iou"],
        classes=det["classes"], imgsz=imgsz, device=det["device"],
    )

    stem = args.video.stem.split("_")[0]
    tag = f"{stem}_{Path(tracker_name).stem}"
    if model != det["model"]:
        tag += f"_{Path(model).stem}"
    if imgsz != det["imgsz"]:
        tag += f"_i{imgsz}"
    args.out.mkdir(parents=True, exist_ok=True)
    gt_path = args.video.with_suffix(".xml")
    gt = load_ground_truth(gt_path) if gt_path.exists() else None
    gt_by_frame: dict[int, list] = defaultdict(list)
    if gt:
        for v in gt.vehicles:
            if v.iframe < args.frames:
                gt_by_frame[v.iframe].append(v)

    writer = None
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=45))
    track_len: Counter = Counter()
    matches: list[tuple] = []  # (gt aracı, iz ID'si | None)
    rows: list[tuple] = []
    t_start = time.perf_counter()
    t_prev, fps_now = t_start, 0.0

    for fr in VideoReader(args.video, fps, max_frames=args.frames):
        tr = tracker.update(fr.image)
        for tid, (x1, y1, x2, y2), c, k in zip(tr.ids, tr.xyxy, tr.conf, tr.cls):
            tid = int(tid)
            track_len[tid] += 1
            trails[tid].append(((x1 + x2) / 2, y2))
            rows.append((fr.index, f"{fr.t:.4f}", tid, *(f"{v:.1f}" for v in (x1, y1, x2, y2)), f"{c:.3f}", int(k)))

        # Yer gerçekliği eşleştirme: plaka merkezi bir iz kutusunun içinde mi?
        # Aracın kutusu plaka kutusunu içerir; birden çok aday varsa en küçük kutu seçilir.
        for v in gt_by_frame.get(fr.index, []):
            px, py = v.plate_center
            inside = [(float((b[2] - b[0]) * (b[3] - b[1])), int(t)) for t, b in zip(tr.ids, tr.xyxy)
                      if b[0] <= px <= b[2] and b[1] <= py <= b[3]]
            matches.append((v, min(inside)[1] if inside else None))

        now = time.perf_counter()
        fps_now = 0.9 * fps_now + 0.1 / max(now - t_prev, 1e-6) if fr.index else 0.0
        t_prev = now
        if not args.no_video:
            if writer is None:
                h, w = fr.image.shape[:2]
                size = (int(w * args.scale), int(h * args.scale))
                writer = cv2.VideoWriter(str(args.out / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            vis = draw(fr.image.copy(), tr, trails, fr.index, fps_now)
            writer.write(cv2.resize(vis, size, interpolation=cv2.INTER_AREA))
    n_frames = fr.index + 1
    elapsed = time.perf_counter() - t_start
    if writer is not None:
        writer.release()

    with open(args.out / f"{tag}_tracks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "track_id", "x1", "y1", "x2", "y2", "conf", "cls"])
        w.writerows(rows)

    long_tracks = {t for t, n in track_len.items() if n >= args.min_len}
    print(f"[{tag}] {n_frames} kare, {elapsed:.1f} s -> {n_frames / elapsed:.1f} FPS (okuma+tespit+takip"
          f"{'' if args.no_video else '+çizim+yazma'})")
    print(f"[{tag}] toplam iz {len(track_len)}, >= {args.min_len} kare: {len(long_tracks)}, "
          f"medyan iz uzunluğu {int(np.median(list(track_len.values())))} kare")
    if matches:
        matched = [(v, t) for v, t in matches if t is not None]
        id_use = Counter(t for _, t in matched)
        merged = sum(n for n in id_use.values() if n > 1)
        orphan = long_tracks - set(id_use)
        miss = [v for v, t in matches if t is None]
        print(f"[{tag}] XML aracı {len(matches)} | eşleşen {len(matched)} ({100 * len(matched) / len(matches):.1f}%) | "
              f"aynı ID'yi paylaşan {merged} | sahipsiz uzun iz {len(orphan)}")
        if miss:
            print(f"[{tag}] eşleşmeyenler (iframe, şerit, moto): "
                  + ", ".join(f"({v.iframe},{v.lane},{'M' if v.moto else 'A'})" for v in miss[:15]))


if __name__ == "__main__":
    main()
