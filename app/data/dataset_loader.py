from __future__ import annotations

from pathlib import Path

import pandas as pd


def _read_csv_auto(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        return pd.read_csv(path)


def read_table(path: str | Path) -> pd.DataFrame:
    """Загружает CSV или Excel-файл."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    if suffix == ".csv":
        return _read_csv_auto(file_path)
    if suffix in {".txt", ".tsv"}:
        return pd.read_csv(file_path, sep=None, engine="python")
    raise ValueError(f"Неподдерживаемый формат файла: {suffix}")


def find_tabular_files(path: str | Path) -> list[Path]:
    target = Path(path)
    if target.is_file():
        return [target]
    if not target.exists():
        raise FileNotFoundError(f"Путь не найден: {target}")
    return sorted(
        [
            item
            for item in target.rglob("*")
            if item.suffix.lower() in {".csv", ".txt", ".tsv", ".xlsx", ".xls"}
        ]
    )
