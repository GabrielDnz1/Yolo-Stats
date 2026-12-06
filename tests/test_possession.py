from futstats.models import FrameResult, Track
from futstats.possession import compute_possession


def fr(i, ball, players):
    """players: lista de (track_id, team, (x, y))"""
    tracks = [Track(tid, "player", (0, 0, 1, 1), team, xy) for tid, team, xy in players]
    return FrameResult(i, i * 0.2, 1, tracks, None, ball)


A = (1, 0, (10.0, 10.0))
B = (2, 1, (20.0, 10.0))


def test_closest_player_owns_ball():
    frames = [fr(i, (10.5, 10.0), [A, B]) for i in range(3)]
    assert compute_possession(frames)[-1] == (0, 1)


def test_ball_far_from_everyone_keeps_last_owner():
    frames = [fr(0, (10.5, 10), [A, B]), fr(1, (10.5, 10), [A, B]), fr(2, (15.0, 10), [A, B])]
    assert compute_possession(frames)[2] == (0, 1)


def test_hysteresis_ignores_single_frame_flip():
    balls = [(10.5, 10)] * 3 + [(19.5, 10)] + [(10.5, 10)] * 2
    frames = [fr(i, b, [A, B]) for i, b in enumerate(balls)]
    assert all(p == (0, 1) for p in compute_possession(frames)[1:])


def test_change_confirmed_after_min_frames():
    balls = [(10.5, 10)] * 3 + [(19.5, 10)] * 3
    out = compute_possession([fr(i, b, [A, B]) for i, b in enumerate(balls)], min_frames=2)
    assert out[-1] == (1, 2)


def test_ball_missing_long_gap_clears_possession():
    balls = [(10.5, 10)] * 3 + [None] * 12
    out = compute_possession([fr(i, b, [A, B]) for i, b in enumerate(balls)], max_ball_gap=10)
    assert out[5] == (0, 1)
    assert out[-1] == (None, None)


def test_player_without_team_ignored():
    ref = (9, None, (10.4, 10.0))
    frames = [fr(i, (10.5, 10), [ref, B]) for i in range(3)]
    assert compute_possession(frames)[-1] == (None, None)


def test_time_gap_between_frames_clears_possession():
    # replay descartado entre os quadros 2 e 3: 20 s sem imagem do jogo
    f = [fr(i, (10.5, 10), [A, B]) for i in range(3)] + [fr(3, (19.5, 10), [A, B]), fr(4, (19.5, 10), [A, B])]
    f[3].t, f[4].t = 20.4, 20.6
    out = compute_possession(f, max_time_gap_s=1.0)
    assert out[3] == (1, 2)   # novo dono imediato, sem herdar o anterior
