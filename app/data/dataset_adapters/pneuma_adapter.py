from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.preprocessing import latlon_to_enu
from app.data.dataset_loader import read_table


def load_pneuma(path: str | Path, vehicle_id: str | int | None = None, platform_z: float = 0.0) -> pd.DataFrame:
    """Загружает траекторию выбранного vehicle_id из pNEUMA."""
    raw = read_table(path)
    columns = {column.lower(): column for column in raw.columns}
    ready_columns = {"time", "platform_x", "platform_y"}
    if ready_columns.issubset(columns):
        df = pd.DataFrame(
            {
                "time": raw[columns["time"]],
                "platform_x": raw[columns["platform_x"]],
                "platform_y": raw[columns["platform_y"]],
                "platform_z": raw[columns["platform_z"]] if "platform_z" in columns else platform_z,
            }
        )
        return df.dropna(subset=["time", "platform_x", "platform_y"])[["time", "platform_x", "platform_y", "platform_z"]]
    time_col = columns.get("time") or columns.get("timestamp")
    vehicle_col = columns.get("vehicle_id") or columns.get("track_id") or columns.get("id")
    if not time_col and vehicle_col:
        return _load_pneuma_wide(raw, vehicle_col, vehicle_id, platform_z)
    if not time_col:
        raise ValueError("В pNEUMA не найдена колонка time/timestamp")
    if vehicle_col and vehicle_id is not None:
        raw = raw[raw[vehicle_col].astype(str) == str(vehicle_id)]
    if raw.empty:
        raise ValueError("Для выбранного vehicle_id нет данных")
    x_col = columns.get("vehicle_x") or columns.get("x")
    y_col = columns.get("vehicle_y") or columns.get("y")
    lat_col = columns.get("latitude") or columns.get("lat")
    lon_col = columns.get("longitude") or columns.get("lon")
    if x_col and y_col:
        df = pd.DataFrame(
            {
                "time": raw[time_col],
                "platform_x": raw[x_col],
                "platform_y": raw[y_col],
                "platform_z": platform_z,
            }
        )
    elif lat_col and lon_col:
        df = pd.DataFrame({"time": raw[time_col], "latitude": raw[lat_col], "longitude": raw[lon_col], "altitude": platform_z})
        df = latlon_to_enu(
            df,
            "latitude",
            "longitude",
            "altitude",
            x_col="platform_x",
            y_col="platform_y",
            z_col="platform_z",
        )
    else:
        raise ValueError("В pNEUMA не найдены координаты x/y или latitude/longitude")
    return df.dropna(subset=["time", "platform_x", "platform_y"])[["time", "platform_x", "platform_y", "platform_z"]]


def list_vehicle_ids(path: str | Path) -> list[str]:
    raw = read_table(path)
    columns = {column.lower(): column for column in raw.columns}
    vehicle_col = columns.get("vehicle_id") or columns.get("track_id") or columns.get("id")
    if not vehicle_col:
        return []
    return sorted(raw[vehicle_col].dropna().astype(str).unique().tolist())


def _load_pneuma_wide(raw: pd.DataFrame, vehicle_col: str, vehicle_id: str | int | None, platform_z: float) -> pd.DataFrame:
    """Разворачивает исходный wide-формат pNEUMA: одна строка - одна траектория vehicle_id."""
    if vehicle_id is not None:
        selected = raw[raw[vehicle_col].astype(str) == str(vehicle_id)]
    else:
        selected = raw.head(1)
    if selected.empty:
        raise ValueError("Для выбранного vehicle_id нет данных")
    row = selected.iloc[0]
    values = row.to_list()
    records = []
    # Первые 4 колонки pNEUMA - атрибуты траектории, далее повторяются блоки:
    # latitude, longitude, speed, longitudinal_acceleration, lateral_acceleration, time.
    for index in range(4, len(values), 6):
        if index + 5 >= len(values):
            break
        lat, lon, _speed, _lon_acc, _lat_acc, time_value = values[index : index + 6]
        if pd.isna(lat) or pd.isna(lon) or pd.isna(time_value):
            continue
        records.append({"time": time_value, "latitude": lat, "longitude": lon, "altitude": platform_z})
    if not records:
        raise ValueError("Не удалось извлечь точки траектории из wide-формата pNEUMA")
    df = pd.DataFrame(records)
    df = latlon_to_enu(df, "latitude", "longitude", "altitude", x_col="platform_x", y_col="platform_y", z_col="platform_z")
    return df[["time", "platform_x", "platform_y", "platform_z"]]
