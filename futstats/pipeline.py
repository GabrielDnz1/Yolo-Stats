"""Orquestra as etapas: vídeo → planos abertos → detecção → rastreamento → campo → equipes → posse → passes → Excel."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd

from .events import assign_goalkeeper_teams, attack_direction, detect_passes
from .export import export_xlsx
from .models import Detection, FrameResult, Point
from .pitch import estimate_homography, to_pitch
from .possession import compute_possession
from .scenes import is_wide_shot, iter_frames
from .stats import confidence_row, team_stats
from .teams import TeamClassifier, assign_teams
from .track import Tracker, best_ball, interpolate_ball

MAX_CROPS_PER_TRACK = 20


class NoWideShotsError(RuntimeError):
    pass


class DetectorLike(Protocol):
    def detect(self, frame: np.ndarray) -> list[Detection]: ...


class KeypointsLike(Protocol):
    def predict(self, frame: np.ndarray) -> dict[str, Point]: ...


def _crop(frame: np.ndarray, bbox) -> np.ndarray | None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return frame[y1:y2, x1:x2].copy()


def _jersey_color_hex(crops: list[np.ndarray]) -> str:
    px = []
    for c in crops:
        top = c[: max(1, c.shape[0] // 2)].reshape(-1, 3)
        hsv = cv2.cvtColor(top[None], cv2.COLOR_BGR2HSV)[0]
        green = (hsv[:, 0] >= 35) & (hsv[:, 0] <= 85) & (hsv[:, 1] >= 60)
        px.append(top[~green])
    allpx = np.concatenate(px) if px else np.zeros((0, 3))
    if len(allpx) == 0:
        return "#??????"
    b, g, r = np.median(allpx, axis=0).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def run(
    video: str,
    out_dir: str,
    fps: float,
    detector: DetectorLike,
    keypoints: KeypointsLike,
    team_names: dict[int, str],
    second_half_start_s: float | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker(frame_rate=max(1, int(round(fps))))
    frames: list[FrameResult] = []
    crops: dict[int, list[np.ndarray]] = defaultdict(list)

    for idx, t, img in iter_frames(video, fps):
        dets = detector.detect(img)
        if not is_wide_shot(img, dets):
            continue
        half = 2 if second_half_start_s is not None and t >= second_half_start_s else 1
        tracks = tracker.update(dets)
        H = estimate_homography(keypoints.predict(img))
        for tr, xy in zip(tracks, to_pitch(H, [((tr.bbox[0] + tr.bbox[2]) / 2, tr.bbox[3]) for tr in tracks])):
            tr.pitch_xy = xy
            if tr.cls == "player" and len(crops[tr.track_id]) < MAX_CROPS_PER_TRACK:
                c = _crop(img, tr.bbox)
                if c is not None:
                    crops[tr.track_id].append(c)
        ball = best_ball(dets)
        ball_img = ball.center() if ball else None
        ball_pitch = to_pitch(H, [ball_img])[0] if ball_img else None
        frames.append(FrameResult(idx, t, half, tracks, ball_img, ball_pitch))

    if not frames:
        raise NoWideShotsError(video)

    for fr, xy in zip(frames, interpolate_ball([f.ball_xy_pitch for f in frames])):
        fr.ball_xy_pitch = xy

    all_crops = [c for cs in crops.values() for c in cs]
    names = dict(team_names)
    if len(all_crops) >= 2:
        clf = TeamClassifier()
        clf.fit(all_crops)
        assign_teams(frames, crops, clf)
        by_team: dict[int, list[np.ndarray]] = defaultdict(list)
        for c in all_crops:
            by_team[clf.predict(c)].append(c)
        names = {k: f"{v} (camisa {_jersey_color_hex(by_team.get(k, []))})" for k, v in team_names.items()}

    directions = {h: attack_direction(frames, h) for h in {f.half for f in frames}}
    assign_goalkeeper_teams(frames, directions)
    possession = compute_possession(frames)
    events = detect_passes(frames, possession)

    _write_parquet(frames, events, out)
    return export_xlsx(team_stats(events, possession, names), confidence_row(), out / "estatisticas.xlsx")


def _write_parquet(frames: list[FrameResult], events, out: Path) -> None:
    rows = []
    for fr in frames:
        for tr in fr.tracks:
            x, y = tr.pitch_xy if tr.pitch_xy else (None, None)
            rows.append((fr.frame_idx, fr.t, fr.half, tr.track_id, tr.cls, tr.team, x, y))
        if fr.ball_xy_pitch:
            rows.append((fr.frame_idx, fr.t, fr.half, -1, "ball", None, *fr.ball_xy_pitch))
    pd.DataFrame(rows, columns=["frame_idx", "t", "half", "track_id", "cls", "team", "x", "y"]).to_parquet(
        out / "frames.parquet", index=False
    )
    pd.DataFrame(
        [
            {"kind": e.kind, "t": e.t, "frame_idx": e.frame_idx, "team": e.team, "player_track": e.player_track,
             "start_x": e.start_xy[0] if e.start_xy else None, "start_y": e.start_xy[1] if e.start_xy else None,
             "end_x": e.end_xy[0] if e.end_xy else None, "end_y": e.end_xy[1] if e.end_xy else None,
             "success": e.success, **{k: v for k, v in e.attrs.items()}}
            for e in events
        ],
        columns=None,
    ).to_parquet(out / "events.parquet", index=False)
