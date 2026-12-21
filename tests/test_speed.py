import numpy as np
import pytest

from vse.calibration.homography import CameraCalibration, LaneCalibration
from vse.eval.metrics import TrackObs, match_gt_to_tracks, speed_metrics
from vse.io.ground_truth import GTVehicle
from vse.speed.estimator import (
    METHODS,
    SpeedConfig,
    SpeedEstimator,
    TrackHistory,
    border_ok,
    estimate_from_history,
    fit_speed,
)
from vse.tracking.tracker import Tracks

FPS = 30.15


def _line(v_mps: float, n: int = 40, noise: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FPS
    xy = np.stack([0.1 * v_mps * t, -v_mps * t], 1) / np.hypot(0.1, 1.0) + rng.normal(0, noise, (n, 2))
    return t, xy


@pytest.mark.parametrize("method", METHODS)
def test_fit_speed_constant_velocity(method):
    t, xy = _line(12.0)
    v, _ = fit_speed(t, xy, method)
    assert v == pytest.approx(12.0, rel=1e-6)


def test_regression_robust_to_noise_and_outliers():
    t, xy = _line(15.0, n=60, noise=0.03)
    xy[[10, 30, 45]] += np.array([0.0, 1.5])  # tek karelik kutu sıçramaları
    v_trim, used = fit_speed(t, xy, "regression", trim_k=3.0)
    assert v_trim == pytest.approx(15.0, abs=0.15)
    assert used <= 57


def test_fit_speed_degenerate():
    assert np.isnan(fit_speed(np.array([0.0]), np.zeros((1, 2)))[0])
    assert np.isnan(fit_speed(np.zeros(3), np.zeros((3, 2)), "endpoints")[0])


def test_config_validation():
    with pytest.raises(ValueError):
        SpeedConfig(method="sihir")
    with pytest.raises(ValueError):
        SpeedConfig(zone="her yer")


def test_border_ok_ignores_top_edge():
    boxes = np.array([[100, 0, 300, 400], [0, 100, 300, 400], [100, 100, 1920, 400], [100, 100, 300, 1080]])
    assert border_ok(boxes, (1920, 1080), 8).tolist() == [True, False, False, False]


def _pixel_cal(m_per_px: float = 0.02) -> CameraCalibration:
    """Tek şerit, piksel -> metre sabit ölçek (perspektifsiz) test kalibrasyonu."""
    H = np.diag([m_per_px, m_per_px, 1.0])
    roi = np.array([[0, 0], [1920, 0], [1920, 1080], [0, 1080]], float)
    meas = np.array([[0, 0], [1920, 0], [1920, 400], [0, 400]], float)
    return CameraCalibration(lanes=[LaneCalibration(1, H, roi, meas)])


def _moving_tracks(n: int, v_px_per_frame: float, y0: float = 1000.0):
    for k in range(n):
        y2 = y0 - v_px_per_frame * k
        yield k, Tracks(np.array([7]), np.array([[900, y2 - 200, 1100, y2]], float), np.array([0.9]), np.array([2]))


def test_estimate_from_history_and_zone():
    cal = _pixel_cal(0.02)  # 10 px/kare * 0.02 m * 30.15 = 6.03 m/s = 21.708 km/h
    est = SpeedEstimator(cal, SpeedConfig(min_points=5))
    for k, tr in _moving_tracks(80, 10.0):
        est.update(k, k / FPS, tr)
    r = est.final(7)
    assert r is not None and r.lane == 1
    assert r.speed_kmh == pytest.approx(10 * 0.02 * FPS * 3.6, rel=1e-6)
    # ölçüm bölgesi (y <= 400) örnekleriyle de aynı hız, daha az nokta
    rm = estimate_from_history(est.history[7], cal, SpeedConfig(zone="measure", min_points=5))
    assert rm.speed_kmh == pytest.approx(r.speed_kmh, rel=1e-6)
    assert rm.n_points < r.n_points


def test_online_window_and_finish():
    cal = _pixel_cal(0.02)
    est = SpeedEstimator(cal, SpeedConfig(window_s=0.5, min_points=5, min_span_s=0.2))
    outs = [est.update(k, k / FPS, tr) for k, tr in _moving_tracks(30, 10.0)]
    assert 7 not in outs[2]  # henüz yeterli örnek yok
    assert outs[-1][7].span_s <= 0.5 + 1e-9
    assert est.pop_finished(now=29 / FPS + 0.1) == {}
    done = est.pop_finished(now=29 / FPS + 2.0)
    assert set(done) == {7} and done[7] is not None
    assert 7 not in est.history


def test_scale_factor_applied():
    cal = _pixel_cal(0.02)
    h = TrackHistory()
    for k in range(20):
        h.add(k, k / FPS, (1000.0, 1000.0 - 10 * k), True, 1, False)
    a = estimate_from_history(h, cal, SpeedConfig())
    b = estimate_from_history(h, cal, SpeedConfig(scale=0.95))
    assert b.speed_kmh == pytest.approx(0.95 * a.speed_kmh)
    c = estimate_from_history(h, cal, SpeedConfig(scale=0.95, lane_scale={1: 1.1, 2: 0.5}))
    assert c.speed_kmh == pytest.approx(0.95 * 1.1 * a.speed_kmh)  # yalnız kendi şeridinin çarpanı


def test_speed_metrics_band():
    m = speed_metrics(np.array([-3.0, 2.0, 2.1, -3.1, 0.0, np.nan]))
    assert m["n"] == 5
    assert m["in_band_pct"] == pytest.approx(60.0)
    assert m["mae"] == pytest.approx((3 + 2 + 2.1 + 3.1) / 5)


def test_match_gt_picks_smallest_containing_box():
    v = GTVehicle(iframe=5, lane=2, moto=False, plate=True, sema=False, plate_box=(100, 100, 20, 10), speed=40.0)
    tracks = {
        1: TrackObs(np.array([4, 5]), np.array([[0, 0, 500, 500], [0, 0, 500, 500]], float)),
        2: TrackObs(np.array([5]), np.array([[90, 50, 150, 130]], float)),
        3: TrackObs(np.array([5]), np.array([[300, 300, 400, 400]], float)),
    }
    assert match_gt_to_tracks([v], tracks) == {0: 2}


def test_history_reference_point_options():
    from vse.eval.metrics import history_from_obs

    cal = _pixel_cal()
    ob = TrackObs(np.array([0, 1]), np.array([[100, 200, 300, 600], [100, 190, 300, 590]], float))
    hb = history_from_obs(ob, FPS, cal, (1920, 1080), 8)
    hc = history_from_obs(ob, FPS, cal, (1920, 1080), 8, point="center")
    assert hb.px[0] == (200.0, 600.0) and hc.px[0] == (200.0, 400.0)
    with pytest.raises(ValueError):
        history_from_obs(ob, FPS, cal, (1920, 1080), 8, point="tavan")
