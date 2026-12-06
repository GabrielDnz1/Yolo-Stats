"""Rastreamento de pessoas (ByteTrack) e interpolação da bola."""
from __future__ import annotations

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from .models import Detection, Point, Track

PERSON_CLASSES = ("player", "goalkeeper", "referee")


class Tracker:
    def __init__(self, frame_rate: int = 5, lost_buffer_s: float = 2.0):
        self._bt = ByteTrackTracker(
            frame_rate=frame_rate,
            lost_track_buffer=max(1, int(lost_buffer_s * frame_rate)),
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
        )

    def update(self, dets: list[Detection]) -> list[Track]:
        people = [d for d in dets if d.cls in PERSON_CLASSES]
        if people:
            svd = sv.Detections(
                xyxy=np.array([d.bbox for d in people], dtype=float),
                confidence=np.array([d.conf for d in people], dtype=float),
                class_id=np.array([PERSON_CLASSES.index(d.cls) for d in people], dtype=int),
            )
        else:
            svd = sv.Detections.empty()
        out = self._bt.update(svd)
        if len(out) == 0 or out.tracker_id is None:
            return []
        return [
            Track(int(tid), PERSON_CLASSES[int(cid)], tuple(map(float, box)))
            for box, cid, tid in zip(out.xyxy, out.class_id, out.tracker_id)
            if tid is not None and int(tid) >= 0
        ]


def best_ball(dets: list[Detection]) -> Detection | None:
    balls = [d for d in dets if d.cls == "ball"]
    return max(balls, key=lambda d: d.conf) if balls else None


def interpolate_ball(points: list[Point | None], max_gap: int = 10) -> list[Point | None]:
    out = list(points)
    known = [i for i, p in enumerate(points) if p is not None]
    for a, b in zip(known, known[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            (xa, ya), (xb, yb) = points[a], points[b]
            for k in range(1, gap + 1):
                f = k / (gap + 1)
                out[a + k] = (xa + (xb - xa) * f, ya + (yb - ya) * f)
    return out
