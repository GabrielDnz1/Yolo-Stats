"""Estatísticas por equipe com os nomes de coluna do usuário (estilo Wyscout)."""
from __future__ import annotations

import pandas as pd

from .models import Event
from .possession import Owner

COLUMNS = [
    "Equipa", "Posse, %", "Passes", "Passes certos, %",
    "Passes para a frente", "Passes para a frente certos, %",
    "Passes para trás", "Passes para trás certos, %",
    "Passes laterais", "Passes laterais certos, %",
    "Passes longos", "Passes longos certos, %",
    "Comprimento médio de passes, m", "Comprimento médio de passes longos, m",
    "Interseções", "Interceções ajust. à posse",
]

_CONF = {
    "Posse, %": "alta", "Passes": "alta", "Passes certos, %": "alta",
    "Passes para a frente": "alta", "Passes para a frente certos, %": "alta",
    "Passes para trás": "alta", "Passes para trás certos, %": "alta",
    "Passes laterais": "alta", "Passes laterais certos, %": "alta",
    "Passes longos": "média", "Passes longos certos, %": "média",
    "Comprimento médio de passes, m": "média", "Comprimento médio de passes longos, m": "média",
    "Interseções": "estimada", "Interceções ajust. à posse": "estimada",
}


def confidence_row() -> dict[str, str]:
    return dict(_CONF)


def _pct(part: int, total: int) -> float:
    return round(100.0 * part / total, 1) if total else 0.0


def _count_ok(passes: list[Event]) -> tuple[int, float]:
    return len(passes), _pct(sum(e.success for e in passes), len(passes))


def _mean_len(passes: list[Event]) -> float:
    ls = [e.attrs["length_m"] for e in passes if "length_m" in e.attrs]
    return round(sum(ls) / len(ls), 1) if ls else 0.0


def possession_adjusted(value: float, possession_pct: float) -> float:
    return round(value * 50.0 / possession_pct, 2) if possession_pct else 0.0


def team_stats(events: list[Event], possession: list[Owner], team_names: dict[int, str]) -> pd.DataFrame:
    owned = [t for t, _ in possession if t is not None]
    rows = []
    for team, name in team_names.items():
        passes = [e for e in events if e.kind == "pass" and e.team == team]
        by_dir = {d: [e for e in passes if e.attrs.get("direction") == d] for d in ("forward", "back", "lateral")}
        longs = [e for e in passes if e.attrs.get("long")]
        inter = sum(1 for e in events if e.kind == "interception" and e.team == team)
        poss = _pct(sum(1 for t in owned if t == team), len(owned))
        n, ok = _count_ok(passes)
        nf, okf = _count_ok(by_dir["forward"])
        nb, okb = _count_ok(by_dir["back"])
        nl, okl = _count_ok(by_dir["lateral"])
        nlg, oklg = _count_ok(longs)
        rows.append([
            name, poss, n, ok, nf, okf, nb, okb, nl, okl, nlg, oklg,
            _mean_len(passes), _mean_len(longs), inter, possession_adjusted(inter, poss),
        ])
    return pd.DataFrame(rows, columns=COLUMNS)
