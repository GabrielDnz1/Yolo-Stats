"""Estruturas de dados compartilhadas entre as etapas do pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 em pixels
Point = tuple[float, float]


@dataclass
class Detection:
    bbox: BBox
    cls: str  # player | goalkeeper | referee | ball
    conf: float

    def foot_point(self) -> Point:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, float(y2))

    def center(self) -> Point:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class Track:
    track_id: int
    cls: str
    bbox: BBox
    team: int | None = None
    pitch_xy: Point | None = None


@dataclass
class FrameResult:
    frame_idx: int
    t: float
    half: int
    tracks: list[Track] = field(default_factory=list)
    ball_xy_img: Point | None = None
    ball_xy_pitch: Point | None = None


@dataclass
class Event:
    kind: str
    t: float
    frame_idx: int
    team: int
    player_track: int | None
    start_xy: Point | None
    end_xy: Point | None
    success: bool
    attrs: dict = field(default_factory=dict)
