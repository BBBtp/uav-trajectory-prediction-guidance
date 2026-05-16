from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class UavParameters:
    type_id: int
    type_code: str
    type_name: str
    movement_character: str
    regression_window: int
    prediction_horizon: int
    dt: float
    max_speed: float
    max_acceleration: float
    max_yaw_rate: float
    max_pitch_rate: float
    k_azimuth: float
    k_elevation: float
    n_azimuth: float
    n_elevation: float
    tracking_sector_azimuth: float
    tracking_sector_elevation: float


def load_uav_types(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Справочник типов БПЛА пуст")
    if "type_code" not in df.columns:
        legacy_codes = {1: "multirotor", 2: "fixed_wing", 3: "high_speed"}
        df["type_code"] = df["type_id"].map(legacy_codes).fillna(df["type_id"].astype(str))
    return df


def _row_to_parameters(data: dict) -> UavParameters:
    return UavParameters(
        type_id=int(data["type_id"]),
        type_code=str(data["type_code"]),
        type_name=str(data["type_name"]),
        movement_character=str(data["movement_character"]),
        regression_window=int(data["regression_window"]),
        prediction_horizon=int(data["prediction_horizon"]),
        dt=float(data["dt"]),
        max_speed=float(data["max_speed"]),
        max_acceleration=float(data["max_acceleration"]),
        max_yaw_rate=float(data["max_yaw_rate"]),
        max_pitch_rate=float(data["max_pitch_rate"]),
        k_azimuth=float(data["k_azimuth"]),
        k_elevation=float(data["k_elevation"]),
        n_azimuth=float(data["n_azimuth"]),
        n_elevation=float(data["n_elevation"]),
        tracking_sector_azimuth=float(data["tracking_sector_azimuth"]),
        tracking_sector_elevation=float(data["tracking_sector_elevation"]),
    )


def get_uav_parameters(path: str, type_id: int | str) -> UavParameters:
    df = load_uav_types(path)
    row = df[(df["type_id"].astype(str) == str(type_id)) | (df["type_code"].astype(str) == str(type_id))]
    if row.empty:
        raise ValueError(f"Тип БПЛА {type_id} не найден")
    return _row_to_parameters(row.iloc[0].to_dict())


def select_uav_parameters(detected_uav_type: str, uav_types_df: pd.DataFrame) -> UavParameters:
    """Выбирает параметры регрессии и управления по автоматически определённому типу."""
    if "type_code" not in uav_types_df.columns:
        uav_types_df = load_uav_types_from_df(uav_types_df)
    row = uav_types_df[uav_types_df["type_code"].astype(str) == str(detected_uav_type)]
    if row.empty:
        raise ValueError(f"Для detected_uav_type={detected_uav_type} нет параметров в uav_types.csv")
    return _row_to_parameters(row.iloc[0].to_dict())


def load_uav_types_from_df(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "type_code" not in result.columns:
        legacy_codes = {1: "multirotor", 2: "fixed_wing", 3: "high_speed"}
        result["type_code"] = result["type_id"].map(legacy_codes).fillna(result["type_id"].astype(str))
    return result
