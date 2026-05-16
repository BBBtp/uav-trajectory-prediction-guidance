from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.core.preprocessing import calculate_motion_angles, latlon_to_enu
from app.data.dataset_loader import find_tabular_files, read_table


TIME_CANDIDATES = ["time", "timestamp", "timestamp_sample", "time (us)", "rosbagTimestamp", "%time", "vehicle_local_position.timestamp"]
X_CANDIDATES = ["uav_x", "x", "local_position_x", "vehicle_local_position.x", "position_x", "field.pose.pose.position.x"]
Y_CANDIDATES = ["uav_y", "y", "local_position_y", "vehicle_local_position.y", "position_y", "field.pose.pose.position.y"]
Z_CANDIDATES = ["uav_z", "z", "alt", "altitude", "local_position_z", "vehicle_local_position.z", "position_z", "gps_altitude", "field.pose.pose.position.z"]
LAT_CANDIDATES = ["latitude", "lat", "vehicle_gps_position.lat", "gps_coord[0]"]
LON_CANDIDATES = ["longitude", "lon", "vehicle_gps_position.lon", "gps_coord[1]"]


def _pick(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _pick_prefixed(columns: list[str], prefixes: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for prefix in prefixes:
        for column_lower, column in lowered.items():
            if column_lower.startswith(prefix.lower()):
                return column
    return None


def _pick_time_for_coordinate(columns: list[str], coordinate_column: str | None) -> str | None:
    if coordinate_column and "_f" in coordinate_column:
        suffix = coordinate_column.rsplit("_f", 1)[-1]
        time_col = _pick(columns, [f"timestamp_sample_f{suffix}", f"timestamp_f{suffix}"])
        if time_col:
            return time_col
    return _pick(columns, TIME_CANDIDATES) or _pick_prefixed(columns, ["timestamp_sample_f", "timestamp_f"])


def _normalized_time(values: pd.Series) -> pd.Series:
    seconds = pd.to_numeric(values, errors="coerce").astype("float64")
    diffs = seconds.dropna().sort_values().diff().dropna()
    positive_diffs = diffs[diffs > 0]
    if not positive_diffs.empty:
        median_dt = float(positive_diffs.median())
        if median_dt > 10_000_000.0:
            seconds = seconds / 1_000_000_000.0
        elif median_dt > 1000.0:
            seconds = seconds / 1_000_000.0
    return seconds


def load_uav_sead(path: str | Path) -> pd.DataFrame:
    """Загружает файл или папку UAV-SEAD и возвращает траекторию БПЛА в едином формате."""
    target = Path(path)
    ulg_files = [target] if target.is_file() and target.suffix.lower() == ".ulg" else sorted(target.rglob("*.ulg")) if target.is_dir() else []
    if ulg_files:
        return _load_ulog(ulg_files[0])
    frames = []
    for file_path in find_tabular_files(path):
        try:
            frames.append(read_table(file_path))
        except Exception:
            continue
    if not frames:
        raise ValueError("Не найдено табличных flight logs UAV-SEAD")
    raw = max(frames, key=len)
    columns = list(raw.columns)
    lat_col = _pick(columns, LAT_CANDIDATES) or _pick_prefixed(columns, ["lat_f"])
    lon_col = _pick(columns, LON_CANDIDATES) or _pick_prefixed(columns, ["lon_f"])
    time_col = _pick_time_for_coordinate(columns, lat_col)
    x_col = _pick(columns, X_CANDIDATES)
    y_col = _pick(columns, Y_CANDIDATES)
    z_col = _pick(columns, Z_CANDIDATES) or _pick_prefixed(columns, ["alt_f"])
    if not time_col:
        raise ValueError("Не удалось найти временную колонку UAV-SEAD")
    if x_col and y_col and z_col:
        result = pd.DataFrame(
            {
                "time": _normalized_time(raw[time_col]),
                "uav_x": raw[x_col],
                "uav_y": raw[y_col],
                "uav_z": raw[z_col],
            }
        )
    else:
        alt_col = z_col
        if not lat_col or not lon_col:
            raise ValueError("Не удалось найти координаты БПЛА в UAV-SEAD")
        result = pd.DataFrame(
            {
                "time": _normalized_time(raw[time_col]),
                "latitude": raw[lat_col],
                "longitude": raw[lon_col],
                "altitude": raw[alt_col] if alt_col else 0.0,
            }
        )
        result = latlon_to_enu(result, "latitude", "longitude", "altitude", x_col="uav_x", y_col="uav_y", z_col="uav_z")
    result = result.dropna(subset=["time", "uav_x", "uav_y", "uav_z"])
    return calculate_motion_angles(result, "uav_x", "uav_y", "uav_z")[
        ["time", "uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"]
    ]


def _load_ulog(path: Path) -> pd.DataFrame:
    """Извлекает локальную позицию из PX4 ULog-файла UAV-SEAD."""
    try:
        from pyulog import ULog
    except ImportError as exc:
        raise ImportError("Для чтения UAV-SEAD .ulg установите зависимость pyulog") from exc
    ulog = ULog(str(path), message_name_filter=["vehicle_local_position", "vehicle_gps_position"])
    try:
        data = ulog.get_dataset("vehicle_local_position").data
        result = pd.DataFrame(
            {
                "time": pd.Series(data["timestamp"], dtype="float64") / 1_000_000.0,
                "uav_x": data["x"],
                "uav_y": data["y"],
                # В PX4 local_position.z задана в NED-системе вниз, для приложения используем высоту вверх.
                "uav_z": -pd.Series(data["z"], dtype="float64"),
            }
        )
    except (KeyError, ValueError):
        data = ulog.get_dataset("vehicle_gps_position").data
        lat = pd.Series(data["lat"], dtype="float64") * 1e-7
        lon = pd.Series(data["lon"], dtype="float64") * 1e-7
        alt = pd.Series(data.get("alt", data.get("alt_ellipsoid")), dtype="float64") / 1000.0
        result = pd.DataFrame(
            {
                "time": pd.Series(data["timestamp"], dtype="float64") / 1_000_000.0,
                "latitude": lat,
                "longitude": lon,
                "altitude": alt,
            }
        )
        result = latlon_to_enu(result, "latitude", "longitude", "altitude", x_col="uav_x", y_col="uav_y", z_col="uav_z")
    result = result.dropna(subset=["time", "uav_x", "uav_y", "uav_z"])
    return calculate_motion_angles(result, "uav_x", "uav_y", "uav_z")[
        ["time", "uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"]
    ]
