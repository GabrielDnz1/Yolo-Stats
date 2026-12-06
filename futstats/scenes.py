"""Leitura do vídeo e filtro de planos abertos (descarta replays, closes e gráficos)."""
from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from .models import Detection

GREEN_MIN_FRACTION = 0.40
MAX_PLAYER_HEIGHT_FRACTION = 0.12


class VideoReadError(RuntimeError):
    pass


def green_fraction(frame: np.ndarray) -> float:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 60, 40), (85, 255, 255))
    return float(np.count_nonzero(mask)) / mask.size


def is_wide_shot(frame: np.ndarray, detections: list[Detection] | None = None) -> bool:
    if green_fraction(frame) < GREEN_MIN_FRACTION:
        return False
    heights = [d.bbox[3] - d.bbox[1] for d in (detections or []) if d.cls in ("player", "goalkeeper")]
    if heights and float(np.median(heights)) >= MAX_PLAYER_HEIGHT_FRACTION * frame.shape[0]:
        return False
    return True


def iter_frames(video_path: str, fps: float) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise VideoReadError(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(src_fps / fps))
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    yield idx, round(idx / src_fps, 3), frame
            idx += 1
    finally:
        cap.release()
