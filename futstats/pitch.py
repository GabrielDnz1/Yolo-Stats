"""Calibração do campo: pontos-chave do gramado → homografia → posições em metros (105 × 68)."""
from __future__ import annotations

import cv2
import numpy as np

from .models import Point

L, W = 105.0, 68.0
_PA_Y = (W - 40.32) / 2   # grande área
_GA_Y = (W - 18.32) / 2   # pequena área


def _side(x_goal: float, sgn: int, tag: str) -> dict[str, Point]:
    return {
        f"{tag}_corner_top": (x_goal, 0.0),
        f"{tag}_corner_bottom": (x_goal, W),
        f"{tag}_pa_goal_top": (x_goal, _PA_Y),
        f"{tag}_pa_goal_bottom": (x_goal, W - _PA_Y),
        f"{tag}_pa_top": (x_goal + sgn * 16.5, _PA_Y),
        f"{tag}_pa_bottom": (x_goal + sgn * 16.5, W - _PA_Y),
        f"{tag}_ga_goal_top": (x_goal, _GA_Y),
        f"{tag}_ga_goal_bottom": (x_goal, W - _GA_Y),
        f"{tag}_ga_top": (x_goal + sgn * 5.5, _GA_Y),
        f"{tag}_ga_bottom": (x_goal + sgn * 5.5, W - _GA_Y),
        f"{tag}_penalty_spot": (x_goal + sgn * 11.0, W / 2),
        # linha da grande área na altura das linhas da pequena área (pontos do dataset Roboflow)
        f"{tag}_pa_ga_top": (x_goal + sgn * 16.5, _GA_Y),
        f"{tag}_pa_ga_bottom": (x_goal + sgn * 16.5, W - _GA_Y),
    }


PITCH_KEYPOINTS: dict[str, Point] = {
    **_side(0.0, 1, "left"),
    **_side(L, -1, "right"),
    "half_top": (L / 2, 0.0),
    "half_bottom": (L / 2, W),
    "circle_top": (L / 2, W / 2 - 9.15),
    "circle_bottom": (L / 2, W / 2 + 9.15),
    "circle_left": (L / 2 - 9.15, W / 2),
    "circle_right": (L / 2 + 9.15, W / 2),
}

# Ordem dos 32 keypoints do dataset Roboflow "football-field-detection" (SoccerPitchConfiguration).
ROBOFLOW_KEYPOINT_ORDER: list[str] = [
    "left_corner_top", "left_pa_goal_top", "left_ga_goal_top", "left_ga_goal_bottom",
    "left_pa_goal_bottom", "left_corner_bottom", "left_ga_top", "left_ga_bottom",
    "left_penalty_spot", "left_pa_top", "left_pa_ga_top", "left_pa_ga_bottom", "left_pa_bottom",
    "half_top", "circle_top", "circle_bottom", "half_bottom",
    "right_pa_top", "right_pa_ga_top", "right_pa_ga_bottom", "right_pa_bottom",
    "right_penalty_spot", "right_ga_top", "right_ga_bottom",
    "right_corner_top", "right_pa_goal_top", "right_ga_goal_top", "right_ga_goal_bottom",
    "right_pa_goal_bottom", "right_corner_bottom",
    "circle_left", "circle_right",
]

MAX_MEDIAN_ERROR_M = 1.5


class KeypointModel:
    """Modelo YOLO-pose; por padrão os keypoints seguem a ordem do dataset Roboflow."""

    def __init__(self, weights: str, min_conf: float = 0.5, order: list[str] | None = None):
        from ultralytics import YOLO  # extra [ml]

        self.model = YOLO(weights)
        self.min_conf = min_conf
        self.names = order or ROBOFLOW_KEYPOINT_ORDER

    def predict(self, frame: np.ndarray) -> dict[str, Point]:
        res = self.model.predict(frame, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            return {}
        xy = res.keypoints.xy[0].tolist()
        conf = res.keypoints.conf[0].tolist() if res.keypoints.conf is not None else [1.0] * len(xy)
        return {n: tuple(p) for n, p, c in zip(self.names, xy, conf) if c >= self.min_conf}


def estimate_homography(img_pts: dict[str, Point], min_points: int = 4) -> np.ndarray | None:
    names = [n for n in img_pts if n in PITCH_KEYPOINTS]
    if len(names) < min_points:
        return None
    src = np.array([img_pts[n] for n in names], np.float32)
    dst = np.array([PITCH_KEYPOINTS[n] for n in names], np.float32)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None
    proj = cv2.perspectiveTransform(src[None], H)[0]
    if float(np.median(np.linalg.norm(proj - dst, axis=1))) > MAX_MEDIAN_ERROR_M:
        return None
    return H


def to_pitch(H: np.ndarray | None, pts: list[Point]) -> list[Point | None]:
    if H is None or not pts:
        return [None] * len(pts)
    proj = cv2.perspectiveTransform(np.array(pts, np.float64)[None], H)[0]
    return [
        (float(x), float(y)) if -5 <= x <= L + 5 and -5 <= y <= W + 5 else None
        for x, y in proj
    ]
