"""YOLO duman testi: videonun birkaç karesinde araç tespiti yapar, hızı ölçer.

Kullanım:
    .venv\\Scripts\\python.exe tools\\yolo_smoke_test.py Datas\\Set04_video01.h264
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 1500, 4500])
    ap.add_argument("--bench", type=int, default=200, help="hız ölçümü için ardışık kare sayısı")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))["detection"]
    model = YOLO(str(ROOT / "models" / cfg["model"]))
    kw = {"conf": cfg["conf"], "iou": cfg["iou"], "classes": cfg["classes"], "imgsz": cfg["imgsz"],
              "device": cfg["device"], "verbose": False}

    cap = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {args.video}")

    targets = sorted(args.frames)
    stem = args.video.stem.split("_")[0]
    args.out.mkdir(parents=True, exist_ok=True)

    # Isınma
    ok, frame = cap.read()
    idx = 0
    model.predict(frame, **kw)

    bench_frames: list[np.ndarray] = []
    while targets:
        if idx == targets[0]:
            res = model.predict(frame, **kw)[0]
            cls = res.boxes.cls.int().tolist()
            counts = {CLASS_NAMES[c]: cls.count(c) for c in set(cls)}
            print(f"[{stem}] kare {idx}: {len(cls)} tespit {counts}")
            out = args.out / f"yolo_{stem}_f{idx}.jpg"
            cv2.imwrite(str(out), res.plot(line_width=2))
            targets.pop(0)
            if len(bench_frames) == 0:
                bench_frames.append(frame)
        if len(bench_frames) and len(bench_frames) < args.bench:
            bench_frames.append(frame)
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
    cap.release()

    # Hız ölçümü (yalnızca model; okuma hariç)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pre = inf = post = 0.0
    for f in bench_frames:
        r = model.predict(f, **kw)[0]
        pre += r.speed["preprocess"]; inf += r.speed["inference"]; post += r.speed["postprocess"]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n = len(bench_frames)
    print(f"[{stem}] {n} kare: {n / dt:.1f} FPS uçtan uca | ort. ön {pre / n:.1f} ms, "
          f"çıkarım {inf / n:.1f} ms, son {post / n:.1f} ms | "
          f"GPU bellek {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
