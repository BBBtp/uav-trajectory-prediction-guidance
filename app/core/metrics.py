from __future__ import annotations

import pandas as pd


def calculate_metrics(results: pd.DataFrame) -> dict[str, float | int]:
    """Считает итоговые показатели качества моделирования."""
    if results.empty:
        return {
            "min_distance": 0.0,
            "mean_distance": 0.0,
            "mean_azimuth_error": 0.0,
            "mean_elevation_error": 0.0,
            "tracking_time_percent": 0.0,
            "tracking_losses": 0,
            "prediction_limited_count": 0,
            "speed_limit_violations": 0,
            "acceleration_limit_violations": 0,
            "mean_type_confidence": 0.0,
            "u_azimuth_saturation_count": 0,
            "u_elevation_saturation_count": 0,
        }
    tracking = results["is_tracking_available"].astype(bool)
    losses = int((tracking.shift(1, fill_value=True) & ~tracking).sum())
    return {
        "min_distance": float(results["distance"].min()),
        "mean_distance": float(results["distance"].mean()),
        "mean_azimuth_error": float(results["azimuth_error"].abs().mean()) if "azimuth_error" in results.columns else float((results["command_azimuth"] - results["los_azimuth"]).abs().mean()),
        "mean_elevation_error": float(results["elevation_error"].abs().mean()) if "elevation_error" in results.columns else float((results["command_elevation"] - results["los_elevation"]).abs().mean()),
        "tracking_time_percent": float(tracking.mean() * 100.0),
        "tracking_losses": losses,
        "prediction_limited_count": int(results["is_prediction_limited"].astype(bool).sum()),
        "speed_limit_violations": int(results.get("is_speed_limit_violated", pd.Series(dtype=bool)).astype(bool).sum()),
        "acceleration_limit_violations": int(results.get("is_acceleration_limit_violated", pd.Series(dtype=bool)).astype(bool).sum()),
        "mean_type_confidence": float(results["type_confidence"].mean()) if "type_confidence" in results.columns else 0.0,
        "u_azimuth_saturation_count": int(results.get("is_u_azimuth_saturated", pd.Series(dtype=bool)).astype(bool).sum()),
        "u_elevation_saturation_count": int(results.get("is_u_elevation_saturated", pd.Series(dtype=bool)).astype(bool).sum()),
    }
