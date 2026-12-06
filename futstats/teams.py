"""Separação das equipes pela cor da camisa (histograma HSV + KMeans k=2)."""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .models import FrameResult


def jersey_feature(crop: np.ndarray) -> np.ndarray:
    top = crop[: max(1, crop.shape[0] // 2)]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    not_green = cv2.bitwise_not(cv2.inRange(hsv, (35, 60, 40), (85, 255, 255)))
    hist = cv2.calcHist([hsv], [0, 1], not_green, [16, 4], [0, 180, 0, 256]).flatten()
    s = hist.sum()
    return hist / s if s > 0 else hist


class TeamClassifier:
    def __init__(self, seed: int = 0):
        self._km = KMeans(n_clusters=2, n_init=10, random_state=seed)

    def fit(self, crops: list[np.ndarray]) -> None:
        self._km.fit(np.stack([jersey_feature(c) for c in crops]))

    def predict(self, crop: np.ndarray) -> int:
        return int(self._km.predict(jersey_feature(crop)[None])[0])


def assign_teams(frames: list[FrameResult], crops_by_track: dict[int, list[np.ndarray]], clf: TeamClassifier) -> None:
    team_of: dict[int, int] = {}
    for tid, crops in crops_by_track.items():
        if crops:
            team_of[tid] = Counter(clf.predict(c) for c in crops).most_common(1)[0][0]
    for fr in frames:
        for tr in fr.tracks:
            if tr.cls == "player" and tr.track_id in team_of:
                tr.team = team_of[tr.track_id]
