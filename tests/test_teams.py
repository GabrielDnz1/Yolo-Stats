import numpy as np

from futstats.models import FrameResult, Track
from futstats.teams import TeamClassifier, assign_teams

RED, BLUE, GREEN = (30, 30, 220), (220, 60, 30), (40, 160, 40)


def crop(bgr, noise=0):
    img = np.zeros((60, 24, 3), np.uint8)
    img[:30] = bgr          # camisa
    img[30:] = GREEN        # gramado/calção
    if noise:
        img = np.clip(img.astype(int) + np.random.default_rng(noise).integers(-15, 15, img.shape), 0, 255).astype(np.uint8)
    return img


def test_two_jersey_colors_split():
    clf = TeamClassifier()
    clf.fit([crop(RED, i + 1) for i in range(10)] + [crop(BLUE, i + 20) for i in range(10)])
    assert clf.predict(crop(RED)) != clf.predict(crop(BLUE))


def _fit():
    clf = TeamClassifier()
    clf.fit([crop(RED)] * 10 + [crop(BLUE)] * 10)
    return clf


def test_track_majority_vote():
    clf = _fit()
    frames = [FrameResult(0, 0.0, 1, [Track(1, "player", (0, 0, 1, 1))])]
    assign_teams(frames, {1: [crop(RED)] * 7 + [crop(BLUE)] * 3}, clf)
    assert frames[0].tracks[0].team == clf.predict(crop(RED))


def test_referee_gets_no_team():
    clf = _fit()
    frames = [FrameResult(0, 0.0, 1, [Track(2, "referee", (0, 0, 1, 1))])]
    assign_teams(frames, {2: [crop(RED)] * 5}, clf)
    assert frames[0].tracks[0].team is None
