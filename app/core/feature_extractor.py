from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "mean_speed",
    "max_speed",
    "min_speed",
    "std_speed",
    "mean_acceleration",
    "max_acceleration",
    "std_acceleration",
    "mean_heading_rate",
    "max_heading_rate",
    "std_heading_rate",
    "mean_vertical_rate",
    "max_vertical_rate",
    "altitude_change",
    "trajectory_smoothness",
    "maneuverability_index",
]


def _safe_std(values: np.ndarray) -> float:
    return float(np.std(values)) if len(values) else 0.0


def extract_motion_features(window_df: pd.DataFrame) -> dict[str, float] | None:
    """Вычисляет признаки движения БПЛА по окну координат."""
    required = {"time", "uav_x", "uav_y", "uav_z"}
    missing = required - set(window_df.columns)
    if missing:
        raise ValueError(f"Для извлечения признаков отсутствуют колонки: {sorted(missing)}")
    if len(window_df) < 4:
        return None
    df = window_df[list(required)].dropna().sort_values("time").drop_duplicates("time")
    if len(df) < 4:
        return None
    time = df["time"].to_numpy(dtype=float)
    position = df[["uav_x", "uav_y", "uav_z"]].to_numpy(dtype=float)
    dt = np.diff(time)
    valid = dt > 0
    if valid.sum() < 3:
        return None
    dt = dt[valid]
    delta = np.diff(position, axis=0)[valid]
    velocity = delta / dt[:, None]
    speed = np.linalg.norm(velocity, axis=1)

    velocity_dt = dt[1:]
    acceleration_vector = np.diff(velocity, axis=0) / velocity_dt[:, None]
    acceleration = np.linalg.norm(acceleration_vector, axis=1)

    heading = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    heading_rate = np.diff(heading) / velocity_dt
    heading_rate_deg = np.abs(np.rad2deg(heading_rate))
    vertical_rate = delta[:, 2] / dt

    std_heading_rate = _safe_std(heading_rate_deg)
    std_acceleration = _safe_std(acceleration)
    trajectory_smoothness = 1.0 / (1.0 + std_heading_rate + std_acceleration)
    normalized_acceleration = min(float(np.max(acceleration) / 10.0) if len(acceleration) else 0.0, 1.0)
    normalized_heading = min(float(np.max(heading_rate_deg) / 90.0) if len(heading_rate_deg) else 0.0, 1.0)
    maneuverability_index = normalized_acceleration + normalized_heading

    return {
        "mean_speed": float(np.mean(speed)),
        "max_speed": float(np.max(speed)),
        "min_speed": float(np.min(speed)),
        "std_speed": _safe_std(speed),
        "mean_acceleration": float(np.mean(acceleration)) if len(acceleration) else 0.0,
        "max_acceleration": float(np.max(acceleration)) if len(acceleration) else 0.0,
        "std_acceleration": std_acceleration,
        "mean_heading_rate": float(np.mean(heading_rate_deg)) if len(heading_rate_deg) else 0.0,
        "max_heading_rate": float(np.max(heading_rate_deg)) if len(heading_rate_deg) else 0.0,
        "std_heading_rate": std_heading_rate,
        "mean_vertical_rate": float(np.mean(vertical_rate)),
        "max_vertical_rate": float(np.max(np.abs(vertical_rate))),
        "altitude_change": float(position[-1, 2] - position[0, 2]),
        "trajectory_smoothness": float(trajectory_smoothness),
        "maneuverability_index": float(maneuverability_index),
    }

