from pathlib import Path

import numpy as np
import pytest

from vse.calibration.homography import (
    CameraCalibration,
    LaneCalibration,
    apply_homography,
    compute_homography,
    points_in_polygon,
    reprojection_error,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "config" / "cameras" / "source"


def _true_H() -> np.ndarray:
    # Bilinen bir perspektif dönüşümü (görüntü -> metre)
    return np.array([[0.01, 0.002, -1.0], [0.0005, 0.03, -0.5], [0.00001, 0.0011, 1.0]])


def test_compute_homography_recovers_known_H():
    H = _true_H()
    img = np.array([[100, 100], [900, 120], [950, 900], [80, 950], [500, 500], [300, 700]], float)
    world = apply_homography(H, img)
    H2 = compute_homography(img, world)
    np.testing.assert_allclose(H2, H / H[2, 2], rtol=1e-6, atol=1e-9)
    assert reprojection_error(H2, img, world) < 1e-6


def test_compute_homography_rectangle_4_8_x_2_0():
    # Makaledeki gibi 4,8 x 2,0 m'lik döngü dikdörtgeni: köşelerden H, sonra ölçü kontrolü
    img = np.array([[600, 300], [900, 305], [1000, 700], [520, 690]], float)
    world = np.array([[0, 0], [2.0, 0], [2.0, 4.8], [0, 4.8]])
    H = compute_homography(img, world)
    w = apply_homography(H, img)
    assert np.linalg.norm(w[3] - w[0]) == pytest.approx(4.8, abs=1e-6)
    assert np.linalg.norm(w[1] - w[0]) == pytest.approx(2.0, abs=1e-6)


def test_compute_homography_needs_4_points():
    with pytest.raises(ValueError):
        compute_homography(np.zeros((3, 2)), np.zeros((3, 2)))


def test_points_in_polygon():
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    got = points_in_polygon(np.array([[5, 5], [10, 5], [11, 5], [-1, -1]]), poly)
    assert got.tolist() == [True, True, False, False]


def _two_lane_cal() -> CameraCalibration:
    I = np.eye(3)
    return CameraCalibration(lanes=[
        LaneCalibration(1, I * 2, np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float),
                        measure=np.array([[0, 0], [10, 0], [10, 5], [0, 5]], float)),
        LaneCalibration(2, I, np.array([[10, 0], [20, 0], [20, 10], [10, 10]], float)),
    ])


def test_lane_assignment_world_and_measure():
    cal = _two_lane_cal()
    pts = np.array([[5, 2], [15, 5], [30, 30], [5, 8]], float)
    lanes = cal.lane_of(pts)
    assert lanes.tolist() == [1, 2, -1, 1]
    w = cal.to_world(pts, lanes)
    np.testing.assert_allclose(w[0], [5, 2])  # I*2 homografi: ölçek iptal olur
    np.testing.assert_allclose(w[1], [15, 5])
    assert np.isnan(w[2]).all()
    assert cal.in_measure(pts, lanes).tolist() == [True, False, False, False]


def test_save_load_roundtrip(tmp_path: Path):
    cal = _two_lane_cal()
    p = tmp_path / "cam.yaml"
    cal.save(p)
    back = CameraCalibration.load(p)
    assert [ln.id for ln in back.lanes] == [1, 2]
    np.testing.assert_allclose(back.lane(1).H, cal.lane(1).H)
    assert back.lane(2).measure is None


@pytest.mark.skipif(not (SRC / "vehicle-dsm_matrix.txt").exists(), reason="kaynak kalibrasyon yok")
def test_luvizon_import_plausible_geometry():
    cal = CameraCalibration.from_luvizon(SRC / "vehicle-dsm_matrix.txt", SRC / "vehicle-dsm_lanes.xml")
    assert [ln.id for ln in cal.lanes] == [1, 2, 3]
    for ln in cal.lanes:
        tl, tr, _br, bl = ln.to_world(ln.measure)
        assert 2.7 < np.linalg.norm(tr - tl) < 3.5  # şerit genişliği (m)
        assert 5.5 < np.linalg.norm(bl - tl) < 7.5  # ölçüm bölgesi boyu (m)
    # Şerit sınırındaki bir nokta en az bir şeride atanmalı, görüntü dışı nokta hiçbirine
    assert cal.lane_of(np.array([[800, 500], [5000, 5000]])).tolist() == [2, -1]
