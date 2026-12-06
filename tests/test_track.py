import os

import pytest

from futstats.models import Detection
from futstats.track import Tracker, interpolate_ball


def test_interpolate_fills_short_gap():
    assert interpolate_ball([(0, 0), None, (2, 2)]) == [(0, 0), (1.0, 1.0), (2, 2)]


def test_interpolate_keeps_long_gap():
    pts = [(0, 0)] + [None] * 11 + [(12, 12)]
    assert interpolate_ball(pts, max_gap=10)[5] is None


def test_interpolate_leaves_edges():
    assert interpolate_ball([None, (1, 1), None]) == [None, (1, 1), None]


def test_tracker_keeps_id_for_moving_box():
    t = Tracker()
    ids = []
    for i in range(5):
        out = t.update([Detection((10 + i, 10, 30 + i, 60), "player", 0.9)])
        ids += [tr.track_id for tr in out]
    assert len(ids) >= 4 and len(set(ids)) == 1


def test_tracker_ignores_ball():
    t = Tracker()
    out = t.update([Detection((10, 10, 14, 14), "ball", 0.9)])
    assert all(tr.cls != "ball" for tr in out)


def test_tracker_keeps_class():
    t = Tracker()
    out = []
    for _ in range(3):
        out = t.update([Detection((10, 10, 30, 60), "referee", 0.9)])
    assert out[0].cls == "referee"


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("FUTSTATS_WEIGHTS"), reason="sem pesos")
def test_detector_runs_on_frame():
    import numpy as np
    from futstats.detect import Detector
    assert isinstance(Detector(os.environ["FUTSTATS_WEIGHTS"]).detect(np.zeros((360, 640, 3), np.uint8)), list)
