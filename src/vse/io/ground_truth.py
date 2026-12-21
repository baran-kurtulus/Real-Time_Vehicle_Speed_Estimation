"""Luvizon vd. (2017) veri setinin XML yer gerçekliği (ground truth) okuyucusu.

Biçim:
    <vehicle iframe lane moto plate radar sema>
        <region x y w h/>                         # plakanın ilk göründüğü karedeki kutusu
        <radar frame_start frame_end speed/>      # yalnız radar="True" ise
    </vehicle>
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


def _bool(s: str | None) -> bool:
    return (s or "").strip().lower() == "true"


@dataclass(frozen=True)
class GTVehicle:
    iframe: int
    lane: int
    moto: bool
    plate: bool
    sema: bool  # trafik ışığından etkilenmiş (semáforo)
    plate_box: tuple[int, int, int, int]  # x, y, w, h (iframe karesinde)
    speed: float | None = None  # km/h, radar ölçümü
    radar_start: int | None = None
    radar_end: int | None = None

    @property
    def plate_center(self) -> tuple[float, float]:
        x, y, w, h = self.plate_box
        return x + w / 2, y + h / 2


@dataclass(frozen=True)
class GroundTruth:
    vehicles: list[GTVehicle]
    total_frames: int | None

    @property
    def with_speed(self) -> list[GTVehicle]:
        return [v for v in self.vehicles if v.speed is not None]


def load_ground_truth(path: str | Path) -> GroundTruth:
    root = ET.parse(path).getroot()
    vehicles: list[GTVehicle] = []
    for v in root.iter("vehicle"):
        reg = v.find("region")
        box = tuple(int(reg.get(k)) for k in ("x", "y", "w", "h")) if reg is not None else (0, 0, 0, 0)
        rad = v.find("radar")
        has_radar = _bool(v.get("radar")) and rad is not None
        vehicles.append(
            GTVehicle(
                iframe=int(v.get("iframe")),
                lane=int(v.get("lane")),
                moto=_bool(v.get("moto")),
                plate=_bool(v.get("plate")),
                sema=_bool(v.get("sema")),
                plate_box=box,  # type: ignore[arg-type]
                speed=float(rad.get("speed")) if has_radar else None,
                radar_start=int(rad.get("frame_start")) if has_radar else None,
                radar_end=int(rad.get("frame_end")) if has_radar else None,
            )
        )
    vf = root.find("videoframes")
    total = int(vf.get("total")) if vf is not None and vf.get("total") else None
    return GroundTruth(vehicles=vehicles, total_frames=total)
