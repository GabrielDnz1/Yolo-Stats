"""Direção de ataque por tempo de jogo e eventos de passe/interceptação."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .models import Event, FrameResult, Point
from .possession import MAX_TIME_GAP_S, Owner

LONG_PASS_M = 45.0
HALF_LENGTH = 52.5


def attack_direction(frames: list[FrameResult], half: int) -> dict[int, int]:
    xs: dict[int, list[float]] = defaultdict(list)
    for fr in frames:
        if fr.half != half:
            continue
        for tr in fr.tracks:
            if tr.cls == "player" and tr.team is not None and tr.pitch_xy is not None:
                xs[tr.team].append(tr.pitch_xy[0])
    means = {t: sum(v) / len(v) for t, v in xs.items() if v}
    if len(means) == 2:
        lo = min(means, key=means.get)
        return {t: (1 if t == lo else -1) for t in means}
    if len(means) == 1:
        (t, m), = means.items()
        d = 1 if m < HALF_LENGTH else -1
        return {t: d, 1 - t: -d}
    return {}


def assign_goalkeeper_teams(frames: list[FrameResult], directions: dict[int, dict[int, int]]) -> None:
    votes: dict[int, Counter] = defaultdict(Counter)
    for fr in frames:
        dirs = directions.get(fr.half, {})
        for tr in fr.tracks:
            if tr.cls != "goalkeeper" or tr.pitch_xy is None:
                continue
            want = 1 if tr.pitch_xy[0] < HALF_LENGTH else -1  # defende o gol esquerdo → ataca +x
            for team, d in dirs.items():
                if d == want:
                    votes[tr.track_id][team] += 1
    team_of = {tid: c.most_common(1)[0][0] for tid, c in votes.items() if c}
    for fr in frames:
        for tr in fr.tracks:
            if tr.cls == "goalkeeper" and tr.track_id in team_of:
                tr.team = team_of[tr.track_id]


def pass_direction(vec: tuple[float, float], attack: int) -> str:
    dx, dy = vec
    n = math.hypot(dx, dy)
    if n == 0:
        return "lateral"
    cos = (dx * attack) / n
    if cos >= math.cos(math.radians(45)) - 1e-9:
        return "forward"
    if cos <= math.cos(math.radians(135)) + 1e-9:
        return "back"
    return "lateral"


def _pos(fr: FrameResult, track_id: int) -> Point | None:
    if fr.ball_xy_pitch is not None:
        return fr.ball_xy_pitch
    for tr in fr.tracks:
        if tr.track_id == track_id:
            return tr.pitch_xy
    return None


def detect_passes(
    frames: list[FrameResult], possession: list[Owner], max_time_gap_s: float = MAX_TIME_GAP_S
) -> list[Event]:
    directions = {h: attack_direction(frames, h) for h in {fr.half for fr in frames}}
    events: list[Event] = []
    for i in range(1, len(frames)):
        (ta, pa), (tb, pb) = possession[i - 1], possession[i]
        if ta is None or tb is None or pa == pb:
            continue
        if frames[i].t - frames[i - 1].t > max_time_gap_s:  # não liga posse através de um corte
            continue
        start, end = _pos(frames[i - 1], pa), _pos(frames[i], pb)
        attrs: dict = {"receiver_track": pb}
        if start is not None and end is not None:
            vec = (end[0] - start[0], end[1] - start[1])
            length = math.hypot(*vec)
            attrs.update(
                length_m=length,
                long=length >= LONG_PASS_M,
                direction=pass_direction(vec, directions.get(frames[i].half, {}).get(ta, 1)),
            )
        fr = frames[i]
        events.append(Event("pass", fr.t, fr.frame_idx, ta, pa, start, end, ta == tb, attrs))
        if ta != tb:
            events.append(Event("interception", fr.t, fr.frame_idx, tb, pb, end, end, True, {}))
    return events
