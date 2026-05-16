from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.constraints import UavParameters


def _predict_one_axis(time: np.ndarray, values: np.ndarray, future_time: float) -> float:
    if len(time) < 2 or np.allclose(time, time[0]):
        return float(values[-1])
    slope, intercept = np.polyfit(time, values, deg=1)
    return float(slope * future_time + intercept)


def predict_linear_position(history: pd.DataFrame, params: UavParameters) -> tuple[np.ndarray, bool]:
    """Прогнозирует положение БПЛА линейной регрессией и применяет ограничение скорости."""
    window = max(2, int(params.regression_window))
    if len(history) < window:
        current = history[["uav_x", "uav_y", "uav_z"]].iloc[-1].to_numpy(dtype=float)
        return current, False
    sample = history.tail(window)
    t = sample["time"].to_numpy(dtype=float).reshape(-1, 1)
    future_t = float(sample["time"].iloc[-1]) + params.prediction_horizon * params.dt
    prediction = []
    for column in ("uav_x", "uav_y", "uav_z"):
        prediction.append(_predict_one_axis(t.reshape(-1), sample[column].to_numpy(dtype=float), future_t))
    predicted = np.array(prediction, dtype=float)
    current = sample[["uav_x", "uav_y", "uav_z"]].iloc[-1].to_numpy(dtype=float)
    displacement = predicted - current
    max_displacement = params.max_speed * params.prediction_horizon * params.dt
    length = float(np.linalg.norm(displacement))
    if length > max_displacement and length > 0:
        predicted = current + displacement / length * max_displacement
        return predicted, True
    return predicted, False


def predict_linear_path(history: pd.DataFrame, params: UavParameters) -> tuple[np.ndarray, bool]:
    """Возвращает прогнозные точки БПЛА от k+1 до k+p."""
    window = max(2, int(params.regression_window))
    if len(history) < window:
        current = history[["uav_x", "uav_y", "uav_z"]].iloc[-1].to_numpy(dtype=float)
        return np.repeat(current[None, :], int(params.prediction_horizon), axis=0), False
    sample = history.tail(window)
    time = sample["time"].to_numpy(dtype=float)
    current_time = float(sample["time"].iloc[-1])
    future_times = np.array([current_time + (step + 1) * params.dt for step in range(int(params.prediction_horizon))], dtype=float)
    points = []
    limited = False
    current = sample[["uav_x", "uav_y", "uav_z"]].iloc[-1].to_numpy(dtype=float)
    max_displacement = params.max_speed * params.dt
    previous = current
    for future_time in future_times:
        predicted = np.array(
            [_predict_one_axis(time, sample[column].to_numpy(dtype=float), float(future_time)) for column in ("uav_x", "uav_y", "uav_z")],
            dtype=float,
        )
        displacement = predicted - previous
        length = float(np.linalg.norm(displacement))
        if length > max_displacement and length > 0:
            predicted = previous + displacement / length * max_displacement
            limited = True
        points.append(predicted)
        previous = predicted
    return np.vstack(points), limited
