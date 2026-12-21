"""İz geçmişinden hız tahmini.

Akış: kutunun alt-orta noktası (yer temas yaklaşımı) -> izin şeridinin homografisi -> metre
-> zaman serisi (t, x, y) -> hız. Aynı çekirdek (`fit_speed`) hem çevrim içi kayan pencere
tahmininde hem iz bittiğindeki nihai tahminde kullanılır.

Geçerli örnek kuralları:
  * kutu görüntü kenarına değmiyor (kesik araçta alt kenar yer temas noktası değildir),
  * nokta bir şeridin içinde,
  * isteğe bağlı: nokta şeridin ölçüm bölgesinde (zone="measure").
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import savgol_filter

from vse.calibration.homography import CameraCalibration
from vse.tracking.tracker import Tracks

METHODS = ("regression", "endpoints", "median_diff", "savgol")


@dataclass
class SpeedConfig:
    method: str = "regression"
    zone: str = "all"  # "all" | "measure"
    window_s: float = 1.0  # çevrim içi tahmin penceresi
    min_points: int = 8
    min_span_s: float = 0.25  # en az bu kadar zaman aralığı
    border_margin_px: float = 8.0
    trim_k: float | None = 3.0  # regresyonda artık > k*MAD olan örnekleri at (None: kapalı)
    scale: float = 1.0  # genel düzeltme çarpanı (ayar kümesinde kalibre edilir)
    lane_scale: dict[int, float] | None = None  # şerit başına çarpan (genel çarpanla çarpılır)

    def factor(self, lane: int) -> float:
        return self.scale * (self.lane_scale or {}).get(lane, 1.0)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"bilinmeyen yöntem: {self.method} (seçenekler: {METHODS})")
        if self.zone not in ("all", "measure"):
            raise ValueError("zone 'all' ya da 'measure' olmalı")


@dataclass(frozen=True)
class SpeedReading:
    speed_kmh: float
    lane: int
    n_points: int
    span_s: float


def fit_speed(t: np.ndarray, xy: np.ndarray, method: str = "regression", trim_k: float | None = 3.0) -> tuple[float, int]:
    """(t, xy) zaman serisinden m/s cinsinden hız ve kullanılan örnek sayısı.

    regression : x(t) ve y(t) için doğrusal uyum, hız = |(eğim_x, eğim_y)|; artık tabanlı aykırı ayıklama
    endpoints  : ilk ve son nokta arası düz mesafe / süre
    median_diff: ardışık örnekler arası anlık hızların medyanı
    savgol     : Savitzky-Golay türevi ile yumuşatılmış anlık hızların medyanı
    """
    t = np.asarray(t, np.float64)
    xy = np.asarray(xy, np.float64)
    n = len(t)
    if n < 2:
        return float("nan"), n
    if method == "endpoints":
        dt = t[-1] - t[0]
        return float(np.linalg.norm(xy[-1] - xy[0]) / dt) if dt > 0 else float("nan"), n
    if method == "median_diff":
        dt = np.diff(t)
        v = np.linalg.norm(np.diff(xy, axis=0), axis=1)[dt > 0] / dt[dt > 0]
        return (float(np.median(v)) if len(v) else float("nan")), n
    if method == "savgol":
        if n < 5:
            return fit_speed(t, xy, "regression", trim_k)
        win = min(n if n % 2 else n - 1, 11)
        dt = float(np.median(np.diff(t)))
        vx = savgol_filter(xy[:, 0], win, 2, deriv=1, delta=dt)
        vy = savgol_filter(xy[:, 1], win, 2, deriv=1, delta=dt)
        return float(np.median(np.hypot(vx, vy))), n

    # regression
    keep = np.ones(n, bool)
    for _ in range(3):
        A = np.stack([t[keep] - t[keep].mean(), np.ones(keep.sum())], axis=1)
        coef, *_ = np.linalg.lstsq(A, xy[keep], rcond=None)  # (2, 2): eğim satırı, sabit satırı
        if trim_k is None:
            break
        pred = np.stack([t - t[keep].mean(), np.ones(n)], axis=1) @ coef
        r = np.linalg.norm(xy - pred, axis=1)
        mad = np.median(r[keep]) * 1.4826 + 1e-3
        new = r <= trim_k * mad
        if new.sum() < max(3, n // 2) or (new == keep).all():
            break
        keep = new
    return float(np.hypot(*coef[0])), int(keep.sum())


@dataclass
class TrackHistory:
    frames: list[int] = field(default_factory=list)
    t: list[float] = field(default_factory=list)
    px: list[tuple[float, float]] = field(default_factory=list)  # alt-orta nokta (görüntü)
    valid: list[bool] = field(default_factory=list)  # kenar kuralı
    lane: list[int] = field(default_factory=list)  # noktanın içinde olduğu şerit (-1 yok)
    in_measure: list[bool] = field(default_factory=list)

    def add(self, frame: int, t: float, px: tuple[float, float], valid: bool, lane: int, in_measure: bool):
        self.frames.append(frame)
        self.t.append(t)
        self.px.append(px)
        self.valid.append(valid)
        self.lane.append(lane)
        self.in_measure.append(in_measure)

    def __len__(self) -> int:
        return len(self.t)


def border_ok(xyxy: np.ndarray, image_size: tuple[int, int], margin: float) -> np.ndarray:
    """Alt-orta noktası güvenilir kutular: alt, sol ve sağ kenara değmeyenler.

    Üst kenar bilerek serbest: araç görüntüden yukarı çıkarken üstü kesilir ama alt kenarı
    (yer temas noktası) hâlâ doğrudur.
    """
    w, h = image_size
    xyxy = np.asarray(xyxy).reshape(-1, 4)
    return (xyxy[:, 0] > margin) & (xyxy[:, 2] < w - margin) & (xyxy[:, 3] < h - margin)


def estimate_from_history(
    hist: TrackHistory, cal: CameraCalibration, cfg: SpeedConfig, last_s: float | None = None
) -> SpeedReading | None:
    """Geçmişin (ya da son `last_s` saniyesinin) geçerli örneklerinden hız."""
    if len(hist) == 0:
        return None
    t = np.asarray(hist.t)
    sel = np.asarray(hist.valid) & (np.asarray(hist.lane) >= 0)
    if cfg.zone == "measure":
        sel &= np.asarray(hist.in_measure)
    if last_s is not None:
        sel &= t >= t[-1] - last_s
    if sel.sum() < cfg.min_points:
        return None
    lanes = np.asarray(hist.lane)[sel]
    lane = Counter(lanes.tolist()).most_common(1)[0][0]  # izin şeridi: çoğunluk oyu
    ts = t[sel]
    span = float(ts[-1] - ts[0])
    if span < cfg.min_span_s:
        return None
    xy = cal.lane(lane).to_world(np.asarray(hist.px)[sel])  # tüm örnekler aynı şerit düzleminde
    v, n = fit_speed(ts, xy, cfg.method, cfg.trim_k)
    if not np.isfinite(v):
        return None
    return SpeedReading(speed_kmh=v * 3.6 * cfg.factor(int(lane)), lane=int(lane), n_points=n, span_s=span)


class SpeedEstimator:
    """Çevrim içi hız tahmini: her karede izleri alır, iz başına güncel hızı döndürür."""

    def __init__(self, cal: CameraCalibration, cfg: SpeedConfig | None = None, image_size: tuple[int, int] | None = None):
        self.cal = cal
        self.cfg = cfg or SpeedConfig()
        self.image_size = image_size or cal.image_size
        self.history: dict[int, TrackHistory] = {}
        self.last_seen: dict[int, float] = {}

    def update(self, frame: int, t: float, tracks: Tracks) -> dict[int, SpeedReading]:
        out: dict[int, SpeedReading] = {}
        if len(tracks) == 0:
            return out
        bc = tracks.bottom_center
        ok = border_ok(tracks.xyxy, self.image_size, self.cfg.border_margin_px)
        lanes = self.cal.lane_of(bc)
        meas = self.cal.in_measure(bc, lanes)
        for i, tid in enumerate(tracks.ids.tolist()):
            h = self.history.setdefault(tid, TrackHistory())
            h.add(frame, t, (float(bc[i, 0]), float(bc[i, 1])), bool(ok[i]), int(lanes[i]), bool(meas[i]))
            self.last_seen[tid] = t
            r = estimate_from_history(h, self.cal, self.cfg, last_s=self.cfg.window_s)
            if r is not None:
                out[tid] = r
        return out

    def final(self, tid: int) -> SpeedReading | None:
        """İzin tüm geçerli örneklerinden nihai hız (iz bittiğinde çağrılır)."""
        h = self.history.get(tid)
        return None if h is None else estimate_from_history(h, self.cal, self.cfg)

    def pop_finished(self, now: float, timeout_s: float = 1.5) -> dict[int, SpeedReading | None]:
        """`timeout_s` boyunca görülmeyen izleri kapatır ve nihai hızlarını döndürür."""
        done = [tid for tid, ts in self.last_seen.items() if now - ts > timeout_s]
        res = {tid: self.final(tid) for tid in done}
        for tid in done:
            self.history.pop(tid, None)
            self.last_seen.pop(tid, None)
        return res
