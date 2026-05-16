from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.constraints import get_uav_parameters
from app.core.feature_extractor import FEATURE_COLUMNS, extract_motion_features
from app.core.guidance_model import run_guidance_simulation
from app.core.metrics import calculate_metrics
from app.core.preprocessing import merge_real_trajectories


def _demo_reference_rows() -> pd.DataFrame:
    time = np.arange(0.0, 12.0, 0.1)
    profiles = {
        "multirotor": pd.DataFrame(
            {
                "time": time,
                "uav_x": 2.0 * time,
                "uav_y": 6.0 * np.sin(time / 4.0),
                "uav_z": 25.0 - 0.5 * time + 0.6 * np.sin(time / 2.0),
            }
        ),
        "fixed_wing": pd.DataFrame(
            {
                "time": time,
                "uav_x": 20.0 * time,
                "uav_y": 10.0 * np.sin(time / 12.0),
                "uav_z": 60.0 + 0.2 * time,
            }
        ),
        "high_speed": pd.DataFrame(
            {
                "time": time,
                "uav_x": 55.0 * time,
                "uav_y": 4.0 * np.sin(time / 18.0),
                "uav_z": 120.0 + 0.1 * time,
            }
        ),
    }
    rows = []
    for uav_type, df in profiles.items():
        for start in range(0, 70, 15):
            window = df.iloc[start : start + 50]
            features = extract_motion_features(window)
            if features:
                rows.append(
                    {
                        "reference_id": f"demo_{uav_type}_{start}",
                        "source_dataset": "demo",
                        "source_mode": "demo",
                        "flight_id": f"demo_{uav_type}",
                        "uav_type": uav_type,
                        "window_start_time": float(window["time"].iloc[0]),
                        "window_end_time": float(window["time"].iloc[-1]),
                        **features,
                    }
                )
    return pd.DataFrame(rows, columns=["reference_id", "source_dataset", "source_mode", "flight_id", "uav_type", "window_start_time", "window_end_time", *FEATURE_COLUMNS])


def build_demo_dataset(project_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Создаёт компактный демонстрационный сценарий без внешних датасетов."""
    root = Path(project_root)
    time = np.arange(0.0, 30.0, 0.1)
    uav_df = pd.DataFrame(
        {
            "time": time,
            "uav_x": 2.1 * time,
            "uav_y": 8.0 * np.sin(time / 6.0),
            "uav_z": 30.0 - 0.68 * time + 0.8 * np.sin(time / 3.0),
        }
    )
    platform_df = pd.DataFrame(
        {
            "time": time,
            "platform_x": 58.0 + 0.8 * time,
            # В начале платформа находится за пределом азимутального сектора,
            # затем входит в сектор сопровождения, что удобно для демонстрации.
            "platform_y": 74.0 * np.exp(-time / 8.0) + 4.0 * np.sin(time / 7.0),
            "platform_z": np.zeros_like(time),
        }
    )
    params = get_uav_parameters(root / "datasets" / "uav_types.csv", 1)
    unified_df = merge_real_trajectories(uav_df, platform_df, params.dt, params.type_id)
    reference_df = _demo_reference_rows()
    uav_types_df = pd.read_csv(root / "datasets" / "uav_types.csv")
    results_df = run_guidance_simulation(unified_df, reference_df, uav_types_df, method="knn", k=3)
    metrics = calculate_metrics(results_df)
    output_dir = root / "datasets" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_dir = root / "datasets" / "reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    uav_df.to_csv(output_dir / "demo_uav.csv", index=False)
    platform_df.to_csv(output_dir / "demo_platform.csv", index=False)
    unified_df.to_csv(output_dir / "demo_unified.csv", index=False)
    reference_df.to_csv(reference_dir / "reference_trajectory_features.csv", index=False)
    return uav_df, platform_df, unified_df, results_df, metrics
