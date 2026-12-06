"""Posse de bola: jogador com equipe mais próximo da bola, com histerese."""
from __future__ import annotations

import math

from .models import FrameResult

Owner = tuple[int | None, int | None]  # (team, track_id)


def _closest(fr: FrameResult, max_dist_m: float) -> Owner | None:
    if fr.ball_xy_pitch is None:
        return None
    bx, by = fr.ball_xy_pitch
    best, best_d = None, max_dist_m
    for tr in fr.tracks:
        if tr.team is None or tr.pitch_xy is None:
            continue
        d = math.hypot(tr.pitch_xy[0] - bx, tr.pitch_xy[1] - by)
        if d <= best_d:
            best, best_d = (tr.team, tr.track_id), d
    return best


def compute_possession(
    frames: list[FrameResult],
    max_dist_m: float = 1.5,
    min_frames: int = 2,
    max_ball_gap: int = 10,
) -> list[Owner]:
    out: list[Owner] = []
    owner: Owner = (None, None)
    cand: Owner | None = None
    cand_n = 0
    missing = 0
    for fr in frames:
        if fr.ball_xy_pitch is None:
            missing += 1
            if missing > max_ball_gap:
                owner, cand, cand_n = (None, None), None, 0
            out.append(owner)
            continue
        missing = 0
        near = _closest(fr, max_dist_m)
        if near is None or near == owner:
            cand, cand_n = None, 0
        else:
            if near == cand:
                cand_n += 1
            else:
                cand, cand_n = near, 1
            if owner == (None, None) or cand_n >= min_frames:
                owner, cand, cand_n = near, None, 0
        out.append(owner)
    return out
