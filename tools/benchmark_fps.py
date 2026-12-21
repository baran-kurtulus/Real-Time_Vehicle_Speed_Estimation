"""Aşama bazlı hız ölçümü: video çözme, tespit+takip, hız/ihlal hesabı (ms/kare) ve uçtan uca FPS.

GPU'yu başka iş kullanmıyorken çalıştırın (sonuçlar karşılaştırma içindir).
Kullanım:
    .venv\\Scripts\\python.exe tools\\benchmark_fps.py --models yolo11n.pt yolo11s.pt yolo11m.pt --imgsz 640 960
"""

from __future__ import annotations

import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from vse.calibration.homography import CameraCalibration
from vse.config import speed_config
from vse.io.video import VideoReader
from vse.speed.estimator import SpeedEstimator
from vse.tracking.tracker import VehicleTracker
from vse.violations.engine import ViolationConfig, ViolationEngine

ROOT = Path(__file__).resolve().parents[1]


def run(video: Path, conf: dict, model: str, imgsz: int, tracker: str, frames: int, warmup: int):
    det, trk = conf["detection"], conf["tracking"]
    tname = str(ROOT / tracker) if (ROOT / tracker).is_file() else tracker
    trk_obj = VehicleTracker(ROOT / "models" / model, tracker=tname, conf=trk["conf"], iou=det["iou"],
                             classes=det["classes"], imgsz=imgsz, device=det["device"])
    cal = CameraCalibration.load(ROOT / conf["calibration"])
    est = SpeedEstimator(cal, speed_config(conf["speed"]))
    eng = ViolationEngine(ViolationConfig(limit_kmh=50))
    t_dec, t_det, t_spd = [], [], []
    it = iter(VideoReader(video, conf["video"]["fps"], max_frames=frames + warmup))
    k = 0
    while True:
        a = time.perf_counter()
        try:
            fr = next(it)
        except StopIteration:
            break
        b = time.perf_counter()
        tr = trk_obj.update(fr.image)
        torch.cuda.synchronize()
        c = time.perf_counter()
        sp = est.update(fr.index, fr.t, tr)
        eng.update_online(sp)
        for tid, r in est.pop_finished(fr.t).items():
            eng.finalize(tid, r, fr.t, fr.index)
        d = time.perf_counter()
        if k >= warmup:
            t_dec.append(b - a)
            t_det.append(c - b)
            t_spd.append(d - c)
        k += 1
    dec, dt, spd = (1000 * np.mean(x) for x in (t_dec, t_det, t_spd))
    total = dec + dt + spd
    return {"model": model, "imgsz": imgsz, "decode_ms": dec, "det_track_ms": dt, "speed_ms": spd,
            "total_ms": total, "fps": 1000 / total, "gpu_mib": torch.cuda.max_memory_allocated() / 2**20}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, default=ROOT / "Datas" / "Set05_video01.h264")
    ap.add_argument("--models", nargs="+", default=["yolo11s.pt"])
    ap.add_argument("--imgsz", nargs="+", type=int, default=[960])
    ap.add_argument("--tracker", default=None)
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "ablation" / "fps.md")
    args = ap.parse_args()
    conf = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    tracker = args.tracker or conf["tracking"]["tracker"]
    rows = []
    for model, imgsz in itertools.product(args.models, args.imgsz):
        torch.cuda.reset_peak_memory_stats()
        r = run(args.video, conf, model, imgsz, tracker, args.frames, args.warmup)
        rows.append(r)
        print(f"{model:12s} {imgsz:4d} | çözme {r['decode_ms']:5.1f} ms, tespit+takip {r['det_track_ms']:5.1f} ms, "
              f"hız+ihlal {r['speed_ms']:4.1f} ms | {r['fps']:5.1f} FPS | GPU {r['gpu_mib']:.0f} MiB")
    lines = ["| Model | imgsz | Çözme (ms) | Tespit+takip (ms) | Hız+ihlal (ms) | Toplam (ms) | FPS | GPU (MiB) |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['imgsz']} | {r['decode_ms']:.1f} | {r['det_track_ms']:.1f} | {r['speed_ms']:.1f} | "
              f"{r['total_ms']:.1f} | {r['fps']:.1f} | {r['gpu_mib']:.0f} |" for r in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"## FPS ({args.video.name}, {args.frames} kare, {torch.cuda.get_device_name(0)})\n\n"
                        + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"tablo: {args.out}")


if __name__ == "__main__":
    main()
