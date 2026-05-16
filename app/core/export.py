from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_results(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Экспортирует результаты моделирования в CSV или Excel."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path

