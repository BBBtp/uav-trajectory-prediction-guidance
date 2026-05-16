from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


UNIFIED_COLUMNS = [
    "time",
    "uav_x",
    "uav_y",
    "uav_z",
    "platform_x",
    "platform_y",
    "platform_z",
    "measured_rel_x",
    "measured_rel_y",
    "measured_rel_z",
    "current_azimuth",
    "current_elevation",
    "uav_type",
]


@dataclass(frozen=True)
class EnuOrigin:
    latitude: float
    longitude: float
    altitude: float = 0.0


def normalize_time(df: pd.DataFrame, time_column: str = "time") -> pd.DataFrame:
    """Приводит временную шкалу к секундам от начала записи."""
    if time_column not in df.columns:
        raise ValueError(f"В датасете отсутствует колонка времени: {time_column}")
    result = df.copy()
    time_values = result[time_column]
    if np.issubdtype(time_values.dtype, np.datetime64):
        seconds = (time_values - time_values.iloc[0]).dt.total_seconds()
    else:
        seconds = pd.to_numeric(time_values, errors="coerce")
        if seconds.isna().any():
            parsed = pd.to_datetime(time_values, errors="coerce")
            if parsed.isna().any():
                raise ValueError("Не удалось распознать временную шкалу")
            seconds = (parsed - parsed.iloc[0]).dt.total_seconds()
        seconds = seconds - float(seconds.iloc[0])
    result[time_column] = seconds.astype(float)
    return result.sort_values(time_column).drop_duplicates(time_column)


def latlon_to_enu(
    df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    alt_col: str | None = None,
    origin: EnuOrigin | None = None,
    x_col: str = "x",
    y_col: str = "y",
    z_col: str = "z",
) -> pd.DataFrame:
    """Преобразует latitude/longitude/altitude в локальную метрическую ENU-систему."""
    if lat_col not in df.columns or lon_col not in df.columns:
        raise ValueError("Для ENU-преобразования нужны latitude и longitude")
    result = df.copy()
    lat = np.deg2rad(pd.to_numeric(result[lat_col], errors="coerce").to_numpy())
    lon = np.deg2rad(pd.to_numeric(result[lon_col], errors="coerce").to_numpy())
    if np.isnan(lat).any() or np.isnan(lon).any():
        raise ValueError("Координаты latitude/longitude содержат нечисловые значения")
    alt = (
        pd.to_numeric(result[alt_col], errors="coerce").fillna(0.0).to_numpy()
        if alt_col and alt_col in result.columns
        else np.zeros(len(result), dtype=float)
    )
    if origin is None:
        origin = EnuOrigin(float(np.rad2deg(lat[0])), float(np.rad2deg(lon[0])), float(alt[0]))
    lat0 = np.deg2rad(origin.latitude)
    lon0 = np.deg2rad(origin.longitude)
    earth_radius = 6378137.0
    result[x_col] = (lon - lon0) * np.cos(lat0) * earth_radius
    result[y_col] = (lat - lat0) * earth_radius
    result[z_col] = alt - origin.altitude
    return result


def calculate_motion_angles(df: pd.DataFrame, x_col: str, y_col: str, z_col: str) -> pd.DataFrame:
    """Вычисляет текущие азимут и угол возвышения по последовательности положений БПЛА."""
    result = df.copy()
    dx = pd.to_numeric(result[x_col], errors="coerce").diff().fillna(0.0)
    dy = pd.to_numeric(result[y_col], errors="coerce").diff().fillna(0.0)
    dz = pd.to_numeric(result[z_col], errors="coerce").diff().fillna(0.0)
    horizontal = np.sqrt(dx.to_numpy() ** 2 + dy.to_numpy() ** 2)
    result["current_azimuth"] = np.rad2deg(np.arctan2(dy, dx))
    result["current_elevation"] = np.rad2deg(np.arctan2(dz, horizontal))
    result.loc[result.index[0], ["current_azimuth", "current_elevation"]] = 0.0
    return result


def _interpolate_to_grid(df: pd.DataFrame, columns: Iterable[str], grid: np.ndarray) -> pd.DataFrame:
    source = normalize_time(df)
    interpolated = {"time": grid}
    for column in columns:
        if column in source.columns:
            values = pd.to_numeric(source[column], errors="coerce").interpolate().bfill().ffill()
            interpolated[column] = np.interp(grid, source["time"].to_numpy(), values.to_numpy())
    return pd.DataFrame(interpolated)


def merge_real_trajectories(
    uav_df: pd.DataFrame,
    platform_df: pd.DataFrame,
    dt: float,
    uav_type: int | str = 1,
) -> pd.DataFrame:
    """Объединяет реальные траектории БПЛА и платформы в исследовательский датасет."""
    if dt <= 0:
        raise ValueError("Шаг дискретизации dt должен быть положительным")
    uav = normalize_time(uav_df)
    platform = normalize_time(platform_df)
    required_uav = {"time", "uav_x", "uav_y", "uav_z"}
    required_platform = {"time", "platform_x", "platform_y", "platform_z"}
    missing_uav = required_uav - set(uav.columns)
    missing_platform = required_platform - set(platform.columns)
    if missing_uav:
        raise ValueError(f"В траектории БПЛА отсутствуют колонки: {sorted(missing_uav)}")
    if missing_platform:
        raise ValueError(f"В траектории платформы отсутствуют колонки: {sorted(missing_platform)}")

    start = max(float(uav["time"].min()), float(platform["time"].min()))
    end = min(float(uav["time"].max()), float(platform["time"].max()))
    if end <= start:
        raise ValueError("Временные диапазоны БПЛА и платформы не пересекаются")
    grid = np.arange(start, end + dt * 0.5, dt)
    uav_cols = ["uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"]
    platform_cols = ["platform_x", "platform_y", "platform_z"]
    merged = pd.merge(
        _interpolate_to_grid(uav, uav_cols, grid),
        _interpolate_to_grid(platform, platform_cols, grid),
        on="time",
        how="inner",
    )
    if "current_azimuth" not in merged.columns or "current_elevation" not in merged.columns:
        merged = calculate_motion_angles(merged, "uav_x", "uav_y", "uav_z")
    merged["measured_rel_x"] = merged["platform_x"] - merged["uav_x"]
    merged["measured_rel_y"] = merged["platform_y"] - merged["uav_y"]
    merged["measured_rel_z"] = merged["platform_z"] - merged["uav_z"]
    merged["uav_type"] = uav_type
    return merged[UNIFIED_COLUMNS]

