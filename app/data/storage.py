from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


class SimulationStorage:
    """Опциональное SQLite-хранилище запусков и результатов."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def save_dataframe(self, table: str, df: pd.DataFrame) -> None:
        with sqlite3.connect(self.db_path) as connection:
            df.to_sql(table, connection, if_exists="replace", index=False)

    def load_dataframe(self, table: str) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as connection:
            return pd.read_sql_query(f"SELECT * FROM {table}", connection)

