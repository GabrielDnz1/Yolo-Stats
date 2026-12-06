import pytest

from futstats.events import assign_goalkeeper_teams, attack_direction, detect_passes, pass_direction
from futstats.models import FrameResult, Track


def frame(i, half, players, ball):
    """players: (track_id, team, (x, y), cls)"""
    tracks = [Track(tid, cls, (0, 0, 1, 1), team, xy) for tid, team, xy, cls in players]
    return FrameResult(i, i * 0.2, half, tracks, None, ball)


# Equipe 0 fica à esquerda (ataca +x); equipe 1 à direita.
LEFT = [(1, 0, (30.0, 30.0), "player"), (2, 0, (40.0, 40.0), "player")]
RIGHT = [(3, 1, (70.0, 30.0), "player"), (4, 1, (80.0, 40.0), "player")]


def test_attack_direction_by_mean_x():
    frames = [frame(0, 1, LEFT + RIGHT, None)]
    assert attack_direction(frames, 1) == {0: 1, 1: -1}


def test_direction_flips_after_halftime():
    swapped = [(t, team, (105 - x, y), c) for t, team, (x, y), c in LEFT + RIGHT]
    frames = [frame(0, 1, LEFT + RIGHT, None), frame(1, 2, swapped, None)]
    assert attack_direction(frames, 2) == {0: -1, 1: 1}


@pytest.mark.parametrize("vec,expected", [((10, 0), "forward"), ((-10, 0), "back"), ((0, 10), "lateral"), ((10, 9), "forward")])
def test_pass_direction(vec, expected):
    assert pass_direction(vec, attack=1) == expected


def test_pass_direction_respects_attack_sign():
    assert pass_direction((10, 0), attack=-1) == "back"


def _seq(owners_xy, half=1):
    frames, poss = [], []
    for i, (owner, ball) in enumerate(owners_xy):
        frames.append(frame(i, half, LEFT + RIGHT, ball))
        poss.append(owner)
    return frames, poss


def test_same_team_change_is_successful_pass():
    frames, poss = _seq([((0, 1), (30, 30)), ((0, 1), (30, 30)), ((0, 2), (40, 40))])
    ev = detect_passes(frames, poss)
    assert [(e.kind, e.success, e.team, e.player_track) for e in ev] == [("pass", True, 0, 1)]
    assert ev[0].attrs["receiver_track"] == 2
    assert ev[0].attrs["length_m"] == pytest.approx(14.142, abs=0.01)


def test_other_team_change_is_failed_pass_and_interception():
    frames, poss = _seq([((0, 1), (30, 30)), ((1, 3), (70, 30))])
    ev = detect_passes(frames, poss)
    assert [(e.kind, e.success, e.team) for e in ev] == [("pass", False, 0), ("interception", True, 1)]


def test_long_pass_threshold_45m():
    frames, poss = _seq([((0, 1), (10, 30)), ((0, 2), (55, 30))])
    assert detect_passes(frames, poss)[0].attrs["long"] is True
    frames, poss = _seq([((0, 1), (10, 30)), ((0, 2), (54, 30))])
    assert detect_passes(frames, poss)[0].attrs["long"] is False


def test_no_pass_across_cleared_possession():
    frames, poss = _seq([((0, 1), (30, 30)), ((None, None), None), ((0, 2), (40, 40))])
    assert detect_passes(frames, poss) == []


def test_goalkeeper_team_from_side():
    gk_left = (9, None, (3.0, 34.0), "goalkeeper")
    frames = [frame(0, 1, LEFT + RIGHT + [gk_left], None)]
    assign_goalkeeper_teams(frames, {1: attack_direction(frames, 1)})
    assert [t.team for t in frames[0].tracks if t.cls == "goalkeeper"] == [0]


def test_no_pass_across_replay_cut():
    from futstats.possession import compute_possession
    frames = [frame(0, 1, LEFT + RIGHT, (30, 30)), frame(1, 1, LEFT + RIGHT, (30, 30)),
              frame(2, 1, LEFT + RIGHT, (40, 40)), frame(3, 1, LEFT + RIGHT, (40, 40))]
    frames[2].t, frames[3].t = 30.0, 30.2
    assert detect_passes(frames, compute_possession(frames, max_dist_m=0.5)) == []
