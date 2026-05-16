from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.constraints import UavParameters, load_uav_types_from_df, select_uav_parameters
from app.core.diagnostics import saturate_control, tracking_loss_reason
from app.core.feature_extractor import extract_motion_features
from app.core.trajectory_predictor import predict_linear_path, predict_linear_position
from app.core.type_classifier_model import CentroidModel, predict_centroid_model
from app.core.type_stabilizer import TypeStabilizer
from app.core.uav_type_identifier import detect_uav_type


RESULT_COLUMNS = [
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
    "distance",
    "los_azimuth",
    "los_elevation",
    "los_azimuth_rate",
    "los_elevation_rate",
    "detected_uav_type",
    "effective_uav_type",
    "candidate_uav_type",
    "candidate_count",
    "type_status",
    "type_confidence",
    "is_type_identification_ready",
    "nearest_reference_id",
    "nearest_reference_type",
    "reference_source_mode",
    "similarity_score",
    "top_k_reference_ids",
    "top_k_reference_types",
    "top_k_distances",
    "selected_regression_window",
    "selected_prediction_horizon",
    "selected_max_speed",
    "selected_max_acceleration",
    "selected_max_yaw_rate",
    "selected_max_pitch_rate",
    "predicted_x",
    "predicted_y",
    "predicted_z",
    "predicted_path_x",
    "predicted_path_y",
    "predicted_path_z",
    "command_azimuth",
    "command_elevation",
    "azimuth_error",
    "elevation_error",
    "raw_u_azimuth",
    "raw_u_elevation",
    "u_azimuth",
    "u_elevation",
    "is_u_azimuth_saturated",
    "is_u_elevation_saturated",
    "is_tracking_available",
    "tracking_loss_reason",
    "is_prediction_limited",
    "is_speed_limit_violated",
    "is_acceleration_limit_violated",
]


def _angle_error(command: float, current: float) -> float:
    """Возвращает ошибку угла в диапазоне [-180; 180] градусов."""
    return (command - current + 180.0) % 360.0 - 180.0


def _max_recent_acceleration(history: pd.DataFrame) -> float:
    if len(history) < 3:
        return 0.0
    time = history["time"].to_numpy(dtype=float)
    position = history[["uav_x", "uav_y", "uav_z"]].to_numpy(dtype=float)
    dt = np.diff(time)
    valid = dt > 0
    if valid.sum() < 2:
        return 0.0
    velocity = np.diff(position, axis=0)[valid] / dt[valid, None]
    acc_dt = dt[valid][1:]
    if len(acc_dt) == 0:
        return 0.0
    acceleration = np.diff(velocity, axis=0) / acc_dt[:, None]
    return float(np.linalg.norm(acceleration, axis=1).max()) if len(acceleration) else 0.0


def _empty_detection(method: str, status: str = "insufficient_window") -> dict[str, object]:
    return {
        "detected_uav_type": "unknown",
        "type_confidence": 0.0,
        "nearest_reference_id": status,
        "nearest_reference_type": "unknown",
        "reference_source_mode": "none",
        "similarity_score": 0.0,
        "method": method,
        "top_k_references": [],
        "neighbors": [],
    }


def _join_top_k(top_k: list[dict[str, object]], key: str, precision: int | None = None) -> str:
    values = []
    for item in top_k:
        value = item.get(key, "")
        if precision is not None and value != "":
            value = f"{float(value):.{precision}f}"
        values.append(str(value))
    return ";".join(values)


def _manual_detection(manual_uav_type: str, method: str) -> dict[str, object]:
    result = _empty_detection(method, "manual_override")
    result.update(
        {
            "detected_uav_type": manual_uav_type,
            "type_confidence": 1.0,
            "nearest_reference_id": "manual_override",
            "nearest_reference_type": manual_uav_type,
            "reference_source_mode": "manual",
            "similarity_score": 1.0,
        }
    )
    return result


def _model_detection(features: dict[str, float], model: CentroidModel, method: str) -> dict[str, object]:
    prediction = predict_centroid_model(model, features)
    detected_type = str(prediction["detected_uav_type"])
    distances = dict(prediction["distances"])
    probabilities = dict(prediction["probabilities"])
    top_k = [
        {
            "reference_id": f"centroid_{label}",
            "source_dataset": "trained_model",
            "source_mode": "model",
            "flight_id": "centroid",
            "uav_type": label,
            "distance": float(distances[label]),
            "similarity_score": float(probabilities[label]),
        }
        for label in sorted(distances, key=distances.get)
    ]
    return {
        "detected_uav_type": detected_type,
        "type_confidence": float(prediction["type_confidence"]),
        "nearest_reference_id": f"centroid_{detected_type}",
        "nearest_reference_type": detected_type,
        "reference_source_mode": "model",
        "similarity_score": float(probabilities[detected_type]),
        "method": method,
        "top_k_references": top_k,
        "neighbors": top_k,
    }


def run_guidance_simulation(
    unified_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    uav_types_df: pd.DataFrame,
    method: str = "knn",
    k: int = 5,
    manual_uav_type: str | None = None,
    confidence_threshold: float = 0.6,
    identification_window: int = 20,
    type_detection_interval_steps: int = 10,
    type_switch_confirmation_count: int = 3,
    disable_type_stabilization: bool = False,
    default_uav_type: str | None = None,
    centroid_model: CentroidModel | None = None,
    measurement_smoothing_alpha: float = 1.0,
) -> pd.DataFrame:
    """Выполняет адаптивный расчёт: признаки -> тип БПЛА -> параметры -> прогноз -> управление."""
    required = {"time", "uav_x", "uav_y", "uav_z", "platform_x", "platform_y", "platform_z"}
    missing = required - set(unified_df.columns)
    if missing:
        raise ValueError(f"В unified dataset отсутствуют колонки: {sorted(missing)}")
    uses_centroid_model = method == "centroid_model"
    if uses_centroid_model and centroid_model is None and manual_uav_type is None:
        raise ValueError("Для method=centroid_model нужна обученная centroid-модель")
    if reference_df.empty and manual_uav_type is None and not uses_centroid_model:
        raise ValueError("Отсутствует reference_trajectory_features.csv. Сформируйте его через tools/build_reference_features.py")

    uav_types = load_uav_types_from_df(uav_types_df)
    fallback_type = manual_uav_type or default_uav_type or str(uav_types["type_code"].iloc[0])
    fallback_params = select_uav_parameters(fallback_type, uav_types)
    stabilizer = TypeStabilizer(
        initial_type=fallback_params.type_code,
        confidence_threshold=confidence_threshold,
        switch_confirmation_count=type_switch_confirmation_count,
    )
    interval = max(1, int(type_detection_interval_steps))
    rows: list[dict[str, object]] = []
    previous_azimuth = None
    previous_elevation = None
    last_detection = _empty_detection(method)
    last_ready = False
    last_stabilized = {
        "effective_uav_type": fallback_params.type_code,
        "candidate_uav_type": "",
        "candidate_count": 0,
        "type_status": "insufficient_window",
    }
    data = unified_df.reset_index(drop=True).copy()
    alpha = float(np.clip(measurement_smoothing_alpha, 0.0, 1.0))
    smoothed_rel: np.ndarray | None = None

    for index, row in data.iterrows():
        measured_rel = np.array([row["platform_x"] - row["uav_x"], row["platform_y"] - row["uav_y"], row["platform_z"] - row["uav_z"]], dtype=float)
        if smoothed_rel is None or alpha >= 1.0:
            smoothed_rel = measured_rel
        else:
            smoothed_rel = alpha * measured_rel + (1.0 - alpha) * smoothed_rel
        rel = smoothed_rel
        distance = float(np.linalg.norm(rel))
        horizontal = float(np.hypot(rel[0], rel[1]))
        los_azimuth = float(np.rad2deg(np.arctan2(rel[1], rel[0])))
        los_elevation = float(np.rad2deg(np.arctan2(rel[2], horizontal)))
        dt = float(data["time"].iloc[index] - data["time"].iloc[index - 1]) if index > 0 else fallback_params.dt
        dt = dt if dt > 0 else fallback_params.dt
        los_azimuth_rate = 0.0 if previous_azimuth is None else _angle_error(los_azimuth, previous_azimuth) / dt
        los_elevation_rate = 0.0 if previous_elevation is None else (los_elevation - previous_elevation) / dt

        should_detect = index % interval == 0 or index == 0
        if manual_uav_type:
            detection = _manual_detection(manual_uav_type, method)
            ready = True
            stabilized = {
                "effective_uav_type": manual_uav_type,
                "candidate_uav_type": "",
                "candidate_count": 0,
                "type_status": "manual_override",
            }
        elif should_detect:
            window_start = max(0, index - identification_window + 1)
            id_window = data.iloc[window_start : index + 1][["time", "uav_x", "uav_y", "uav_z"]]
            features = extract_motion_features(id_window)
            if features is None:
                detection = _empty_detection(method)
                ready = False
                stabilized = {
                    "effective_uav_type": stabilizer.effective_uav_type,
                    "candidate_uav_type": stabilizer.candidate_uav_type,
                    "candidate_count": stabilizer.candidate_count,
                    "type_status": "insufficient_window",
                }
            else:
                if uses_centroid_model:
                    detection = _model_detection(features, centroid_model, method)
                else:
                    detection = detect_uav_type(features, reference_df, method=method, k=k)
                ready = True
                if disable_type_stabilization:
                    stabilized = {
                        "effective_uav_type": str(detection["detected_uav_type"]),
                        "candidate_uav_type": "",
                        "candidate_count": 0,
                        "type_status": "changed" if str(detection["detected_uav_type"]) != stabilizer.effective_uav_type else "stable",
                    }
                    stabilizer.effective_uav_type = str(detection["detected_uav_type"])
                else:
                    stabilized = stabilizer.update(str(detection["detected_uav_type"]), float(detection["type_confidence"]))
            last_detection = detection
            last_ready = ready
            last_stabilized = stabilized
        else:
            detection = last_detection
            ready = last_ready
            stabilized = {**last_stabilized}
            if stabilized["type_status"] not in {"insufficient_window", "manual_override", "candidate", "uncertain"}:
                stabilized["type_status"] = "stable"

        effective_type = str(stabilized["effective_uav_type"])
        params = select_uav_parameters(effective_type, uav_types)
        history = data.iloc[: index + 1]
        predicted, speed_limited = predict_linear_position(history, params)
        predicted_path, path_limited = predict_linear_path(history, params)
        speed_limited = bool(speed_limited or path_limited)
        max_acceleration = _max_recent_acceleration(history.tail(max(params.regression_window + 2, 4)))
        acceleration_violated = max_acceleration > params.max_acceleration

        future_platform = np.array([row["platform_x"], row["platform_y"], row["platform_z"]], dtype=float)
        future_rel = future_platform - predicted
        future_horizontal = float(np.hypot(future_rel[0], future_rel[1]))
        command_azimuth = float(np.rad2deg(np.arctan2(future_rel[1], future_rel[0])))
        command_elevation = float(np.rad2deg(np.arctan2(future_rel[2], future_horizontal)))
        current_azimuth = float(row["current_azimuth"]) if "current_azimuth" in data.columns else los_azimuth
        current_elevation = float(row["current_elevation"]) if "current_elevation" in data.columns else los_elevation
        azimuth_error = _angle_error(command_azimuth, current_azimuth)
        elevation_error = command_elevation - current_elevation
        raw_u_azimuth = params.k_azimuth * azimuth_error + params.n_azimuth * los_azimuth_rate
        raw_u_elevation = params.k_elevation * elevation_error + params.n_elevation * los_elevation_rate
        u_azimuth, azimuth_saturated = saturate_control(raw_u_azimuth, params.max_yaw_rate)
        u_elevation, elevation_saturated = saturate_control(raw_u_elevation, params.max_pitch_rate)
        loss_reason = tracking_loss_reason(command_azimuth, command_elevation, params.tracking_sector_azimuth, params.tracking_sector_elevation)
        top_k = list(detection.get("top_k_references", detection.get("neighbors", [])))

        rows.append(
            {
                "time": float(row["time"]),
                "uav_x": float(row["uav_x"]),
                "uav_y": float(row["uav_y"]),
                "uav_z": float(row["uav_z"]),
                "platform_x": float(row["platform_x"]),
                "platform_y": float(row["platform_y"]),
                "platform_z": float(row["platform_z"]),
                "measured_rel_x": float(rel[0]),
                "measured_rel_y": float(rel[1]),
                "measured_rel_z": float(rel[2]),
                "distance": distance,
                "los_azimuth": los_azimuth,
                "los_elevation": los_elevation,
                "los_azimuth_rate": los_azimuth_rate,
                "los_elevation_rate": los_elevation_rate,
                "detected_uav_type": detection["detected_uav_type"],
                "effective_uav_type": effective_type,
                "candidate_uav_type": stabilized["candidate_uav_type"],
                "candidate_count": int(stabilized["candidate_count"]),
                "type_status": stabilized["type_status"],
                "type_confidence": float(detection["type_confidence"]),
                "is_type_identification_ready": bool(ready),
                "nearest_reference_id": detection["nearest_reference_id"],
                "nearest_reference_type": detection["nearest_reference_type"],
                "reference_source_mode": detection["reference_source_mode"],
                "similarity_score": float(detection["similarity_score"]),
                "top_k_reference_ids": _join_top_k(top_k, "reference_id"),
                "top_k_reference_types": _join_top_k(top_k, "uav_type"),
                "top_k_distances": _join_top_k(top_k, "distance", precision=4),
                "selected_regression_window": params.regression_window,
                "selected_prediction_horizon": params.prediction_horizon,
                "selected_max_speed": params.max_speed,
                "selected_max_acceleration": params.max_acceleration,
                "selected_max_yaw_rate": params.max_yaw_rate,
                "selected_max_pitch_rate": params.max_pitch_rate,
                "predicted_x": predicted[0],
                "predicted_y": predicted[1],
                "predicted_z": predicted[2],
                "predicted_path_x": ";".join(f"{value:.3f}" for value in predicted_path[:, 0]),
                "predicted_path_y": ";".join(f"{value:.3f}" for value in predicted_path[:, 1]),
                "predicted_path_z": ";".join(f"{value:.3f}" for value in predicted_path[:, 2]),
                "command_azimuth": command_azimuth,
                "command_elevation": command_elevation,
                "azimuth_error": azimuth_error,
                "elevation_error": elevation_error,
                "raw_u_azimuth": raw_u_azimuth,
                "raw_u_elevation": raw_u_elevation,
                "u_azimuth": u_azimuth,
                "u_elevation": u_elevation,
                "is_u_azimuth_saturated": azimuth_saturated,
                "is_u_elevation_saturated": elevation_saturated,
                "is_tracking_available": loss_reason == "none",
                "tracking_loss_reason": loss_reason,
                "is_prediction_limited": bool(speed_limited),
                "is_speed_limit_violated": bool(speed_limited),
                "is_acceleration_limit_violated": bool(acceleration_violated),
            }
        )
        previous_azimuth = los_azimuth
        previous_elevation = los_elevation
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
