from pathlib import Path

import cv2
import numpy as np
import pytest

from vse.io.ground_truth import load_ground_truth
from vse.io.video import VideoReader
from vse.tracking.tracker import Tracks

XML = """<?xml version="1.0" ?>
<GroundTruthRoot>
  <gtruth>
    <vehicle iframe="1" lane="2" moto="False" plate="True" radar="False" sema="False">
      <region h="21" w="83" x="787" y="479"/>
    </vehicle>
    <vehicle iframe="16" lane="3" moto="True" plate="True" radar="True" sema="True">
      <region h="32" w="114" x="1537" y="915"/>
      <radar frame_end="56" frame_start="16" speed="32.68"/>
    </vehicle>
  </gtruth>
  <videoframes total="19744"/>
</GroundTruthRoot>
"""


def test_ground_truth_parse(tmp_path: Path):
    p = tmp_path / "gt.xml"
    p.write_text(XML, encoding="utf-8")
    gt = load_ground_truth(p)
    assert gt.total_frames == 19744
    assert len(gt.vehicles) == 2
    a, b = gt.vehicles
    assert a.speed is None and a.radar_start is None and not a.moto
    assert b.speed == pytest.approx(32.68)
    assert (b.radar_start, b.radar_end, b.lane) == (16, 56, 3)
    assert b.moto and b.sema
    assert b.plate_center == pytest.approx((1537 + 57, 915 + 16))
    assert gt.with_speed == [b]


def _write_video(path: Path, n: int) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
    assert w.isOpened()
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 10 % 256, np.uint8))
    w.release()


def test_video_reader_index_time_start(tmp_path: Path):
    p = tmp_path / "v.avi"
    _write_video(p, 10)
    frames = list(VideoReader(p, fps=30.15, start=3, max_frames=4))
    assert [f.index for f in frames] == [3, 4, 5, 6]
    assert frames[0].t == pytest.approx(3 / 30.15)
    assert frames[0].image.shape == (48, 64, 3)
    assert len(list(VideoReader(p, fps=30.15))) == 10  # sonuna kadar


def test_video_reader_errors(tmp_path: Path):
    with pytest.raises(ValueError):
        VideoReader(tmp_path / "x.avi", fps=0)
    with pytest.raises(FileNotFoundError):
        list(VideoReader(tmp_path / "yok.avi", fps=30))


def test_tracks_bottom_center_and_empty():
    t = Tracks(np.array([1, 2]), np.array([[0, 0, 10, 20], [100, 50, 140, 90.0]]),
               np.array([0.9, 0.5]), np.array([2, 3]))
    np.testing.assert_allclose(t.bottom_center, [[5, 20], [120, 90]])
    assert len(Tracks.empty()) == 0
