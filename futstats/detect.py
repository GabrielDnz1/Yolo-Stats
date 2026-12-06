"""Detector YOLO (Ultralytics). Importa ultralytics só quando usado (extra [ml])."""
from __future__ import annotations

import numpy as np

from .models import Detection

CLASS_ALIASES = {"player": "player", "goalkeeper": "goalkeeper", "referee": "referee", "ball": "ball"}


class Detector:
    def __init__(self, weights: str, conf: float = 0.3, ball_conf: float = 0.15):
        from ultralytics import YOLO  # extra [ml]

        self.model = YOLO(weights)
        self.conf = conf
        self.ball_conf = ball_conf

    def _run(self, img: np.ndarray, conf: float, dx: int = 0, dy: int = 0) -> list[Detection]:
        res = self.model.predict(img, conf=conf, verbose=False)[0]
        names = res.names
        out = []
        for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            cls = CLASS_ALIASES.get(str(names[int(k)]).lower())
            if cls is None:
                continue
            x1, y1, x2, y2 = box
            out.append(Detection((x1 + dx, y1 + dy, x2 + dx, y2 + dy), cls, float(c)))
        return out

    def detect(self, frame: np.ndarray) -> list[Detection]:
        dets = [d for d in self._run(frame, self.ball_conf) if d.cls == "ball" or d.conf >= self.conf]
        if any(d.cls == "ball" for d in dets):
            return dets
        # Bola pequena: repete em 4 recortes sobrepostos (estilo SAHI), só para a bola.
        h, w = frame.shape[:2]
        th, tw = int(h * 0.6), int(w * 0.6)
        for y in (0, h - th):
            for x in (0, w - tw):
                dets += [d for d in self._run(frame[y:y + th, x:x + tw], self.ball_conf, x, y) if d.cls == "ball"]
        return dets
