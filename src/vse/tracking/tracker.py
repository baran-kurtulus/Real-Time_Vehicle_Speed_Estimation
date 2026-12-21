"""YOLO tespiti + çoklu nesne takibi (Ultralytics içindeki ByteTrack / BoT-SORT / OC-SORT ...).

Takip sınıftan bağımsızdır (agnostic NMS): YOLO aynı aracı karede "car", diğerinde
"truck" diyebildiği için sınıf yalnız raporlama amacıyla tutulur.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class Tracks:
    """Tek bir karedeki aktif izler (N adet)."""

    ids: np.ndarray  # (N,) int
    xyxy: np.ndarray  # (N, 4) float, piksel
    conf: np.ndarray  # (N,) float
    cls: np.ndarray  # (N,) int, COCO sınıfı

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def bottom_center(self) -> np.ndarray:
        """Kutunun alt-orta noktası (N, 2): aracın yere temas noktası yaklaşımı."""
        return np.stack([(self.xyxy[:, 0] + self.xyxy[:, 2]) / 2, self.xyxy[:, 3]], axis=1)

    @classmethod
    def empty(cls) -> Tracks:
        return cls(np.empty(0, int), np.empty((0, 4)), np.empty(0), np.empty(0, int))


class VehicleTracker:
    def __init__(
        self,
        model: str | Path,
        tracker: str = "bytetrack.yaml",
        conf: float = 0.1,
        iou: float = 0.5,
        classes: list[int] | None = None,
        imgsz: int = 960,
        device: int | str = 0,
    ):
        self.model = YOLO(str(model))
        self.kw = {
            "tracker": tracker,
            "conf": conf,
            "iou": iou,
            "classes": classes,
            "imgsz": imgsz,
            "device": device,
            "agnostic_nms": True,
            "persist": True,
            "verbose": False,
        }

    def update(self, image: np.ndarray) -> Tracks:
        res = self.model.track(image, **self.kw)[0]
        b = res.boxes
        if b is None or b.id is None or len(b) == 0:
            return Tracks.empty()
        return Tracks(
            ids=b.id.int().cpu().numpy(),
            xyxy=b.xyxy.cpu().numpy(),
            conf=b.conf.cpu().numpy(),
            cls=b.cls.int().cpu().numpy(),
        )
