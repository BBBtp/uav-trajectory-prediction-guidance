from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.preprocessing import calculate_motion_angles
from app.data.dataset_loader import read_table


def load_drone_tracking(path: str | Path) -> pd.DataFrame:
    """Загружает ground-truth 3D-траекторию дрона Cenek Albl."""
    raw = read_table(path)
    columns = {column.lower(): column for column in raw.columns}
    time_col = columns.get("time") or columns.get("timestamp") or columns.get("frame")
    x_col = columns.get("drone_x") or columns.get("uav_x") or columns.get("x")
    y_col = columns.get("drone_y") or columns.get("uav_y") or columns.get("y")
    z_col = columns.get("drone_z") or columns.get("uav_z") or columns.get("z")
    if not all([time_col, x_col, y_col, z_col]):
        raise ValueError("Не найдены обязательные колонки 3D-траектории: time/x/y/z")
    df = pd.DataFrame({"time": raw[time_col], "uav_x": raw[x_col], "uav_y": raw[y_col], "uav_z": raw[z_col]})
    df = df.dropna(subset=["time", "uav_x", "uav_y", "uav_z"])
    return calculate_motion_angles(df, "uav_x", "uav_y", "uav_z")[
        ["time", "uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"]
    ]

