"""Hız ihlali kural motoru.

İki karar katmanı:
  * çevrim içi uyarı (alert): kayan pencere hızı ardışık `confirm_frames` okumada eşiği aşarsa
    erken uyarı üretir (gürültüye karşı histerezis); ekranda gösterim içindir.
  * nihai karar (violation): iz bittiğinde, ölçüm bölgesinden hesaplanan nihai hız eşiği
    aşarsa ihlal kaydı oluşur. Değerlendirme ve kayıt bu karara dayanır.

Eşik = limit + tolerans. Tolerans, ölçüm belirsizliğine karşı sürücü lehine paydır
(ör. Brezilya'da 100 km/h'e kadar 7 km/h; Türkiye'de uygulamada %10 gibi). Varsayılan 0: saf limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vse.speed.estimator import SpeedReading


@dataclass
class ViolationConfig:
    limit_kmh: float = 60.0
    tolerance_kmh: float = 0.0
    tolerance_pct: float = 0.0  # limitin yüzdesi olarak ek pay
    confirm_frames: int = 5  # çevrim içi uyarı için ardışık aşım sayısı
    lane_limits: dict[int, float] | None = None  # şerit başına farklı limit (isteğe bağlı)

    def threshold(self, lane: int | None = None) -> float:
        limit = (self.lane_limits or {}).get(lane, self.limit_kmh) if lane is not None else self.limit_kmh
        return limit + self.tolerance_kmh + limit * self.tolerance_pct / 100.0

    def limit(self, lane: int | None = None) -> float:
        return (self.lane_limits or {}).get(lane, self.limit_kmh) if lane is not None else self.limit_kmh


@dataclass(frozen=True)
class Violation:
    track_id: int
    lane: int
    speed_kmh: float
    limit_kmh: float
    threshold_kmh: float
    t: float  # karar anı (s)
    frame: int

    @property
    def excess_kmh(self) -> float:
        return self.speed_kmh - self.limit_kmh


def is_violation(speed_kmh: float, cfg: ViolationConfig, lane: int | None = None) -> bool:
    return speed_kmh > cfg.threshold(lane)


@dataclass
class ViolationEngine:
    cfg: ViolationConfig = field(default_factory=ViolationConfig)
    _streak: dict[int, int] = field(default_factory=dict)
    alerted: set[int] = field(default_factory=set)

    def update_online(self, readings: dict[int, SpeedReading]) -> set[int]:
        """Bu karede (yeni ya da süren) uyarı durumundaki izler."""
        active = set()
        for tid, r in readings.items():
            if is_violation(r.speed_kmh, self.cfg, r.lane):
                self._streak[tid] = self._streak.get(tid, 0) + 1
            else:
                self._streak[tid] = 0
            if self._streak[tid] >= self.cfg.confirm_frames:
                self.alerted.add(tid)
            if tid in self.alerted:
                active.add(tid)
        return active

    def finalize(self, tid: int, reading: SpeedReading | None, t: float, frame: int) -> Violation | None:
        """İz kapandığında nihai karar; ihlal yoksa None."""
        self._streak.pop(tid, None)
        self.alerted.discard(tid)
        if reading is None or not is_violation(reading.speed_kmh, self.cfg, reading.lane):
            return None
        return Violation(track_id=tid, lane=reading.lane, speed_kmh=reading.speed_kmh,
                         limit_kmh=self.cfg.limit(reading.lane), threshold_kmh=self.cfg.threshold(reading.lane),
                         t=t, frame=frame)
