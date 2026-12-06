import cv2
import numpy as np
import pytest


def solid(bgr, h=360, w=640):
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = bgr
    return img


def write_video(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(f)
    vw.release()
    return str(path)


@pytest.fixture
def tmp_video_25fps_2s(tmp_path):
    return write_video(tmp_path / "green.mp4", [solid((40, 160, 40)) for _ in range(50)])


@pytest.fixture
def dark_video(tmp_path):
    return write_video(tmp_path / "dark.mp4", [solid((20, 20, 20)) for _ in range(25)])
