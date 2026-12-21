from pathlib import Path

import numpy as np
import pytest

from vse.eval.violation_metrics import confusion
from vse.speed.estimator import SpeedReading
from vse.storage.events import EventStore, anonymize_crop
from vse.violations.engine import Violation, ViolationConfig, ViolationEngine, is_violation


def R(v: float, lane: int = 2) -> SpeedReading:
    return SpeedReading(speed_kmh=v, lane=lane, n_points=10, span_s=0.5)


def test_threshold_with_tolerances_and_lane_limits():
    cfg = ViolationConfig(limit_kmh=50, tolerance_kmh=2, tolerance_pct=10, lane_limits={1: 40})
    assert cfg.threshold() == pytest.approx(57.0)
    assert cfg.threshold(1) == pytest.approx(46.0)
    assert cfg.limit(1) == 40 and cfg.limit(3) == 50
    assert is_violation(57.01, cfg) and not is_violation(57.0, cfg)  # eşit değer ihlal değil


def test_online_alert_needs_consecutive_readings():
    eng = ViolationEngine(ViolationConfig(limit_kmh=50, confirm_frames=3))
    assert eng.update_online({1: R(55)}) == set()
    assert eng.update_online({1: R(55)}) == set()
    assert eng.update_online({1: R(49)}) == set()  # seri bozuldu
    for _ in range(2):
        eng.update_online({1: R(56)})
    assert eng.update_online({1: R(56)}) == {1}
    assert eng.update_online({1: R(45)}) == {1}  # onaylanan uyarı iz boyunca sürer


def test_finalize_decision_and_cleanup():
    eng = ViolationEngine(ViolationConfig(limit_kmh=50, confirm_frames=1))
    eng.update_online({1: R(60), 2: R(60)})
    v = eng.finalize(1, R(53.5, lane=3), t=10.0, frame=301)
    assert isinstance(v, Violation) and v.lane == 3 and v.excess_kmh == pytest.approx(3.5)
    assert eng.finalize(2, R(49.0), t=11.0, frame=330) is None  # çevrim içi uyarı olsa da nihai hız karar verir
    assert eng.finalize(3, None, t=12.0, frame=360) is None
    assert eng.alerted == set()


def test_confusion_counts_unmeasured_as_missed():
    gt = np.array([55, 52, 45, 40, 60])
    est = np.array([54, np.nan, 51, 39, 61])
    c = confusion(gt, est, ViolationConfig(limit_kmh=50))
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1)
    assert c["precision"] == pytest.approx(2 / 3) and c["recall"] == pytest.approx(2 / 3)


def test_event_store_roundtrip_and_evidence(tmp_path: Path):
    crop = np.random.default_rng(0).integers(0, 255, (80, 60, 3), dtype=np.uint8)
    with EventStore(tmp_path / "ev.db", "SetX", tmp_path / "evidence", anonymize=True) as st:
        st.add(Violation(7, 2, 58.234, 50, 50, 12.5, 377), crop)
        st.add(Violation(8, 1, 51.0, 50, 50, 13.0, 392), None)
        rows = st.all()
    assert [r["track_id"] for r in rows] == [7, 8]
    assert rows[0]["excess_kmh"] == pytest.approx(8.23) and rows[1]["evidence"] is None
    assert (tmp_path / "evidence" / rows[0]["evidence"]).exists()


def test_anonymize_blurs_only_lower_half():
    crop = np.random.default_rng(1).integers(0, 255, (100, 80, 3), dtype=np.uint8)
    out = anonymize_crop(crop)
    assert np.array_equal(out[:50], crop[:50])
    assert out[50:].std() < crop[50:].std()
