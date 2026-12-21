"""Video okuma. Ham .h264 dosyalarında FPS bilgisi olmadığından FPS dışarıdan verilir."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int  # 0 tabanlı kare numarası
    t: float  # saniye cinsinden zaman damgası = index / fps
    image: np.ndarray  # BGR, HxWx3


class VideoReader:
    """Kareleri sırayla okur; zaman damgasını kare sayısı ve sabit FPS'ten üretir.

    Ham H.264 akışında arama (seek) güvenilir olmadığından `start` kareye kadar
    kareler `grab()` ile atlanır (yalnız çözme, dönüştürme yok).
    """

    def __init__(self, path: str | Path, fps: float, start: int = 0, max_frames: int | None = None):
        if fps <= 0:
            raise ValueError("fps pozitif olmalı")
        self.path = Path(path)
        self.fps = fps
        self.start = start
        self.max_frames = max_frames

    def __iter__(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path), cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise FileNotFoundError(f"Video açılamadı: {self.path}")
        try:
            for _ in range(self.start):
                if not cap.grab():
                    return
            idx = self.start
            while self.max_frames is None or idx - self.start < self.max_frames:
                ok, img = cap.read()
                if not ok:
                    return
                yield Frame(idx, idx / self.fps, img)
                idx += 1
        finally:
            cap.release()
