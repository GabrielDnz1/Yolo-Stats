import cv2
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from conftest import solid, write_video
from futstats.cli import app
from futstats.models import Detection
from futstats.pipeline import NoWideShotsError, run
from futstats.pitch import PITCH_KEYPOINTS

SX, SY = 6.0, 5.0  # pixels por metro no vídeo sintético
RED, BLUE = (30, 30, 220), (220, 60, 30)
# (track, cor, posição em metros) — 2 por equipe
PLAYERS = [("r1", RED, (30, 30)), ("r2", RED, (40, 40)), ("b1", BLUE, (70, 30)), ("b2", BLUE, (80, 40))]


def box(xy):
    x, y = xy[0] * SX, xy[1] * SY
    return (x - 7, y - 30, x + 7, y)


def synthetic_video(path):
    frames = []
    for _ in range(50):
        f = solid((40, 160, 40))
        for _, color, xy in PLAYERS:
            x1, y1, x2, y2 = map(int, box(xy))
            cv2.rectangle(f, (x1, y1), (x2, y1 + 15), color, -1)
        frames.append(f)
    return write_video(path, frames)


class FakeDetector:
    def __init__(self):
        self.n = 0

    def detect(self, frame):
        owner = PLAYERS[0] if self.n < 5 else PLAYERS[1]   # passe r1 → r2 no meio do vídeo
        self.n += 1
        bx, by = owner[2][0] * SX + 3, owner[2][1] * SY
        dets = [Detection(box(xy), "player", 0.9) for _, _, xy in PLAYERS]
        return dets + [Detection((bx - 2, by - 2, bx + 2, by + 2), "ball", 0.8)]


class FakeKeypoints:
    def predict(self, frame):
        names = ["left_corner_top", "left_corner_bottom", "half_top", "half_bottom", "circle_top", "circle_left"]
        return {n: (PITCH_KEYPOINTS[n][0] * SX, PITCH_KEYPOINTS[n][1] * SY) for n in names}


def test_end_to_end_with_fakes(tmp_path):
    video = synthetic_video(tmp_path / "jogo.mp4")
    xlsx = run(video, str(tmp_path / "out"), 5, FakeDetector(), FakeKeypoints(), {0: "A", 1: "B"})
    df = pd.read_excel(xlsx, sheet_name="Equipas")
    assert len(df) == 2
    assert df["Passes"].sum() == 1
    assert df["Passes certos, %"].max() == 100.0
    assert (tmp_path / "out" / "frames.parquet").exists()
    assert (tmp_path / "out" / "events.parquet").exists()


def test_no_wide_shots_raises(dark_video, tmp_path):
    import pytest
    with pytest.raises(NoWideShotsError):
        run(dark_video, str(tmp_path / "o"), 5, FakeDetector(), FakeKeypoints(), {0: "A", 1: "B"})


def test_cli_no_wide_shots_exits_cleanly(dark_video, tmp_path, monkeypatch):
    monkeypatch.setattr("futstats.cli._load_models", lambda w, p: (FakeDetector(), FakeKeypoints()))
    r = CliRunner().invoke(app, ["analyze", dark_video, "--out", str(tmp_path / "o"), "--weights", "w.pt", "--pitch-weights", "p.pt"])
    assert r.exit_code == 2
    assert "Nenhum plano aberto encontrado no vídeo." in r.output


def test_cli_unreadable_video(tmp_path, monkeypatch):
    monkeypatch.setattr("futstats.cli._load_models", lambda w, p: (FakeDetector(), FakeKeypoints()))
    bad = tmp_path / "x.mp4"
    bad.write_text("não é vídeo")
    r = CliRunner().invoke(app, ["analyze", str(bad), "--out", str(tmp_path / "o"), "--weights", "w.pt", "--pitch-weights", "p.pt"])
    assert r.exit_code == 2
    assert "Não foi possível ler o vídeo" in r.output


def test_write_parquet_without_events(tmp_path):
    from futstats.pipeline import _write_parquet
    _write_parquet([], [], tmp_path)
    ev = pd.read_parquet(tmp_path / "events.parquet")
    assert ev.empty and "kind" in ev.columns


def test_diagnostics_counts_each_stage(tmp_path):
    import json
    video = synthetic_video(tmp_path / "jogo.mp4")
    run(video, str(tmp_path / "out"), 5, FakeDetector(), FakeKeypoints(), {0: "A", 1: "B"})
    d = json.loads((tmp_path / "out" / "diagnostico.json").read_text())
    assert d["quadros_lidos"] == 10
    assert d["quadros_plano_aberto"] == 10
    assert d["quadros_com_calibracao"] == 10
    assert d["quadros_com_bola_detectada"] == 10
    assert d["quadros_com_bola_no_campo"] == 10
    assert sorted(d["jogadores_por_equipe"]) == ["0", "1"]
    assert d["quadros_com_posse"] >= 8
    assert d["distancia_bola_jogador_m"]["p50"] < 1.5
