"""Linha de comando: futstats analyze VIDEO ..."""
from __future__ import annotations

import typer

from .pipeline import NoWideShotsError, run
from .scenes import VideoReadError

app = typer.Typer(help="Análise de adversário a partir de transmissão de TV.", no_args_is_help=True)


@app.callback()
def _main() -> None:
    pass


def _load_models(weights: str, pitch_weights: str):
    from .detect import Detector
    from .pitch import KeypointModel

    return Detector(weights), KeypointModel(pitch_weights)


@app.command()
def analyze(
    video: str = typer.Argument(..., help="Arquivo de vídeo (MP4) da transmissão."),
    out: str = typer.Option("out", help="Pasta de saída."),
    fps: float = typer.Option(5.0, help="Quadros analisados por segundo (5 sem GPU, até 25 com GPU)."),
    weights: str = typer.Option(..., help="Pesos YOLO do detector (player/goalkeeper/referee/ball)."),
    pitch_weights: str = typer.Option(..., help="Pesos YOLO-pose dos pontos do campo."),
    home: str = typer.Option("Equipe 1", help="Nome da equipe 1."),
    away: str = typer.Option("Equipe 2", help="Nome da equipe 2."),
    second_half: float = typer.Option(None, help="Segundo do vídeo em que começa o 2º tempo."),
) -> None:
    detector, keypoints = _load_models(weights, pitch_weights)
    try:
        path = run(video, out, fps, detector, keypoints, {0: home, 1: away}, second_half)
    except VideoReadError:
        typer.echo(f"Não foi possível ler o vídeo: {video}")
        raise typer.Exit(2)
    except NoWideShotsError:
        typer.echo("Nenhum plano aberto encontrado no vídeo.")
        raise typer.Exit(2)
    typer.echo(f"Estatísticas salvas em {path}")
