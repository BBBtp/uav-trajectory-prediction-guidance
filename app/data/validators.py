from __future__ import annotations

import pandas as pd


def validate_columns(df: pd.DataFrame, required_columns: list[str]) -> list[str]:
    """Возвращает список отсутствующих обязательных колонок."""
    return [column for column in required_columns if column not in df.columns]


def validation_message(df: pd.DataFrame, required_columns: list[str]) -> str:
    missing = validate_columns(df, required_columns)
    if missing:
        return "Отсутствуют обязательные колонки: " + ", ".join(missing)
    return "Проверка пройдена"


def ensure_not_empty(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        raise ValueError(f"Датасет {name} пуст")

