import pandas as pd
import pytest

from futstats.export import export_xlsx
from futstats.models import Event
from futstats.stats import COLUMNS, confidence_row, team_stats

NAMES = {0: "Casa", 1: "Fora"}


def p(team, ok, direction="forward", length=10.0):
    return Event("pass", 0, 0, team, 1, (0, 0), (length, 0), ok,
                 {"length_m": length, "direction": direction, "long": length >= 45})


def test_pass_accuracy_percent():
    ev = [p(0, True)] * 8 + [p(0, False)] * 2
    df = team_stats(ev, [(0, 1)] * 10, NAMES).set_index("Equipa")
    assert df.loc["Casa", "Passes"] == 10
    assert df.loc["Casa", "Passes certos, %"] == pytest.approx(80.0)


def test_possession_percent():
    df = team_stats([], [(0, 1)] * 6 + [(1, 3)] * 4 + [(None, None)] * 5, NAMES).set_index("Equipa")
    assert df.loc["Casa", "Posse, %"] == pytest.approx(60.0)


def test_possession_adjusted_interceptions():
    ev = [Event("interception", 0, 0, 0, 1, None, None, True, {})] * 10
    df = team_stats(ev, [(0, 1)] * 40 + [(1, 3)] * 60, NAMES).set_index("Equipa")
    assert df.loc["Casa", "Interseções"] == 10
    assert df.loc["Casa", "Interceções ajust. à posse"] == pytest.approx(12.5)


def test_direction_and_long_columns():
    ev = [p(0, True, "back"), p(0, False, "back"), p(0, True, "forward", 50.0)]
    df = team_stats(ev, [(0, 1)], NAMES).set_index("Equipa")
    assert df.loc["Casa", "Passes para trás"] == 2
    assert df.loc["Casa", "Passes para trás certos, %"] == pytest.approx(50.0)
    assert df.loc["Casa", "Passes longos"] == 1
    assert df.loc["Casa", "Comprimento médio de passes longos, m"] == pytest.approx(50.0)


def test_empty_team_has_zeros_not_errors():
    df = team_stats([], [], NAMES)
    assert list(df.columns) == COLUMNS
    assert df["Passes"].tolist() == [0, 0]


def test_every_column_has_confidence():
    assert set(confidence_row()) == set(COLUMNS) - {"Equipa"}
    assert set(confidence_row().values()) <= {"alta", "média", "estimada"}


def test_export_has_both_sheets(tmp_path):
    out = tmp_path / "s.xlsx"
    export_xlsx(team_stats([], [], NAMES), confidence_row(), out)
    assert pd.ExcelFile(out).sheet_names == ["Equipas", "Confiança"]
