import numpy as np

from futstats.pitch import PITCH_KEYPOINTS, estimate_homography, to_pitch

H_TRUE = np.array([[8.0, 1.5, 100.0], [0.2, 5.0, 50.0], [0.0005, 0.002, 1.0]])


def project(H, pts):
    p = np.c_[np.array(pts, float), np.ones(len(pts))] @ H.T
    return [tuple(v) for v in p[:, :2] / p[:, 2:]]


def test_has_32_keypoints_inside_pitch():
    assert len(PITCH_KEYPOINTS) == 32
    assert all(0 <= x <= 105 and 0 <= y <= 68 for x, y in PITCH_KEYPOINTS.values())


def test_roundtrip_known_homography():
    names = list(PITCH_KEYPOINTS)[:10]
    img = dict(zip(names, project(H_TRUE, [PITCH_KEYPOINTS[n] for n in names])))
    H = estimate_homography(img)
    assert H is not None
    got = to_pitch(H, [img[n] for n in names])
    err = max(np.hypot(g[0] - PITCH_KEYPOINTS[n][0], g[1] - PITCH_KEYPOINTS[n][1]) for g, n in zip(got, names))
    assert err < 0.1


def test_too_few_points_returns_none():
    names = list(PITCH_KEYPOINTS)[:3]
    assert estimate_homography({n: (i * 10.0, i * 7.0) for i, n in enumerate(names)}) is None


def test_none_h_gives_none_positions():
    assert to_pitch(None, [(1, 1)]) == [None]


def test_point_outside_pitch_is_none():
    assert to_pitch(np.eye(3), [(500.0, 500.0), (50.0, 30.0)]) == [None, (50.0, 30.0)]
