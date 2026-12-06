from conftest import solid
from futstats.models import Detection
from futstats.scenes import is_wide_shot, iter_frames


def test_green_frame_is_wide():
    assert is_wide_shot(solid((40, 160, 40)))


def test_dark_frame_not_wide():
    assert not is_wide_shot(solid((20, 20, 20)))


def test_closeup_players_not_wide():
    dets = [Detection((0, 0, 50, 400), "player", 0.9)] * 3
    assert not is_wide_shot(solid((40, 160, 40), h=720), dets)


def test_small_players_still_wide():
    dets = [Detection((0, 0, 20, 50), "player", 0.9)] * 3
    assert is_wide_shot(solid((40, 160, 40), h=720), dets)


def test_iter_frames_samples_fps(tmp_video_25fps_2s):
    frames = list(iter_frames(tmp_video_25fps_2s, fps=5))
    assert len(frames) == 10
    assert frames[1][1] == 0.2
