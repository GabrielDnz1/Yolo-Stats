"""Exportação para Excel: aba de estatísticas e aba de confiança por coluna."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_xlsx(df: pd.DataFrame, conf: dict[str, str], path: str | Path) -> Path:
    path = Path(path)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Equipas", index=False)
        pd.DataFrame({"Estatística": list(conf), "Confiança": list(conf.values())}).to_excel(
            xw, sheet_name="Confiança", index=False
        )
    return path
