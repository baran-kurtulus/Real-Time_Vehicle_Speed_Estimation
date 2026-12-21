"""Şerit başına homografi kalibrasyonu: görüntü pikseli -> yer düzlemi (metre).

Koordinat sistemi (her şerit kendi yerel sistemine sahiptir):
    x: şerit genişliği yönünde, y: aracın ilerleme yönünün TERSİ
    (görüntüde yukarı giden araç için dünya y'si azalır), birim metre.
Hız yalnız yer değiştirme büyüklüğünden hesaplandığı için şeritler arası ortak orijin gerekmez.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

Polygon = np.ndarray  # (K, 2) float, görüntü pikseli


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(N, 2) noktalara 3x3 homografiyi uygular."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return pts.copy()
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)


def compute_homography(image_pts: np.ndarray, world_pts: np.ndarray) -> np.ndarray:
    """>= 4 nokta çiftinden homografi (4'ten fazlaysa en küçük kareler, aykırı değer yoksa)."""
    image_pts = np.asarray(image_pts, np.float64)
    world_pts = np.asarray(world_pts, np.float64)
    if len(image_pts) < 4 or image_pts.shape != world_pts.shape:
        raise ValueError("en az 4 eşleşen nokta çifti gerekli")
    H, _ = cv2.findHomography(image_pts, world_pts, method=0)
    if H is None:
        raise ValueError("homografi hesaplanamadı (noktalar doğrusal olabilir)")
    return H / H[2, 2]


def reprojection_error(H: np.ndarray, image_pts: np.ndarray, world_pts: np.ndarray) -> float:
    """Dünya düzlemindeki ortalama hata (metre)."""
    return float(np.linalg.norm(apply_homography(H, image_pts) - np.asarray(world_pts), axis=1).mean())


def points_in_polygon(pts: np.ndarray, poly: Polygon) -> np.ndarray:
    """(N, 2) noktaların çokgen içinde olup olmadığı (kenar dahil)."""
    contour = np.asarray(poly, np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in pts], bool)


@dataclass
class LaneCalibration:
    id: int
    H: np.ndarray  # 3x3, görüntü pikseli -> metre
    roi: Polygon  # şeridin görüntüdeki çokgeni
    measure: Polygon | None = None  # ölçüm bölgesi (isteğe bağlı)

    def to_world(self, pts: np.ndarray) -> np.ndarray:
        return apply_homography(self.H, pts)


@dataclass
class CameraCalibration:
    lanes: list[LaneCalibration]
    image_size: tuple[int, int] = (1920, 1080)  # (w, h)
    meta: dict = field(default_factory=dict)

    def lane(self, lane_id: int) -> LaneCalibration:
        for ln in self.lanes:
            if ln.id == lane_id:
                return ln
        raise KeyError(lane_id)

    def lane_of(self, pts: np.ndarray) -> np.ndarray:
        """Her nokta için şerit ID'si; hiçbir şeritte değilse -1. Örtüşmede ilk şerit kazanır."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        out = np.full(len(pts), -1, int)
        for ln in self.lanes:
            free = out == -1
            if free.any():
                inside = points_in_polygon(pts[free], ln.roi)
                out[np.flatnonzero(free)[inside]] = ln.id
        return out

    def in_measure(self, pts: np.ndarray, lane_ids: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        out = np.zeros(len(pts), bool)
        for ln in self.lanes:
            sel = np.asarray(lane_ids) == ln.id
            if sel.any() and ln.measure is not None:
                out[sel] = points_in_polygon(pts[sel], ln.measure)
        return out

    def to_world(self, pts: np.ndarray, lane_ids: np.ndarray) -> np.ndarray:
        """Her noktayı kendi şeridinin homografisiyle metreye taşır; şeritsiz noktalar NaN."""
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        out = np.full((len(pts), 2), np.nan)
        for ln in self.lanes:
            sel = np.asarray(lane_ids) == ln.id
            if sel.any():
                out[sel] = ln.to_world(pts[sel])
        return out

    # ---- G/Ç ----
    def save(self, path: str | Path) -> None:
        def poly(p):
            return None if p is None else np.asarray(p).round(2).tolist()

        data = {
            "image_size": list(self.image_size),
            "meta": self.meta,
            "lanes": [
                {"id": ln.id, "H": np.asarray(ln.H).tolist(), "roi": poly(ln.roi), "measure": poly(ln.measure)}
                for ln in self.lanes
            ],
        }
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CameraCalibration:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        lanes = [
            LaneCalibration(
                id=int(ln["id"]),
                H=np.array(ln["H"], np.float64),
                roi=np.array(ln["roi"], np.float64),
                measure=None if ln.get("measure") is None else np.array(ln["measure"], np.float64),
            )
            for ln in d["lanes"]
        ]
        return cls(lanes=lanes, image_size=tuple(d.get("image_size", (1920, 1080))), meta=d.get("meta", {}))

    @classmethod
    def from_luvizon(cls, matrix_txt: str | Path, lanes_xml: str | Path, ipm_px_per_m: float = 60.0) -> CameraCalibration:
        """vehicle-dsm (Luvizon vd., MIT) `dataset/matrix.txt` + `dataset/lanes.xml` dosyalarından.

        Orijinal matrisler görüntüyü 60 piksel = 1 m ölçekli IPM düzlemine taşır
        (speed.cpp: ref_dist_pixels = 60); burada doğrudan metreye ölçeklenir.
        """
        vals = np.array(Path(matrix_txt).read_text().split(), np.float64)
        if len(vals) % 9:
            raise ValueError("matrix.txt 3x3 matrislerden oluşmalı")
        Hs = vals.reshape(-1, 3, 3)
        S = np.diag([1 / ipm_px_per_m, 1 / ipm_px_per_m, 1.0])

        root = ET.parse(lanes_xml).getroot()

        def quad(el) -> np.ndarray:  # saat yönünde: TL, TR, BR, BL
            return np.array(
                [[float(el.find(k).get("x")), float(el.find(k).get("y"))]
                 for k in ("pTopLeft", "pTopRight", "pBotRight", "pBotLeft")]
            )

        rois = {int(e.get("id")): quad(e) for e in root.iter("lane")}
        meas = {int(e.get("id")): quad(e) for e in root.iter("measure")}
        lanes = [
            LaneCalibration(id=i, H=S @ Hs[i - 1], roi=rois[i], measure=meas.get(i))
            for i in sorted(rois)
        ]
        return cls(lanes=lanes, meta={"source": "Luvizon vd. vehicle-dsm (MIT): dataset/matrix.txt, dataset/lanes.xml",
                                      "units": "metre", "ipm_px_per_m": ipm_px_per_m})
