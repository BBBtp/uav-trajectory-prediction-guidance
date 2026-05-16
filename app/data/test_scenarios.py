from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.core.preprocessing import merge_real_trajectories


def _save_scenario(root: Path, name: str, uav_df: pd.DataFrame, platform_df: pd.DataFrame) -> None:
    output = root / "datasets" / "processed" / "test_scenarios"
    output.mkdir(parents=True, exist_ok=True)
    unified = merge_real_trajectories(uav_df, platform_df, dt=0.1, uav_type="demo")
    unified.to_csv(output / f"{name}.csv", index=False)
    uav_df.to_csv(output / f"{name}_uav.csv", index=False)
    platform_df.to_csv(output / f"{name}_platform.csv", index=False)


def generate_test_scenarios(project_root: str | Path) -> None:
    """Создаёт компактные demo-сценарии для проверки диагностических флагов."""
    root = Path(project_root)
    time = np.arange(0.0, 30.0, 0.1)
    normal_uav = pd.DataFrame({"time": time, "uav_x": 2.0 * time, "uav_y": 4.0 * np.sin(time / 6.0), "uav_z": 28.0 - 0.55 * time})
    normal_platform = pd.DataFrame({"time": time, "platform_x": 55.0 + 0.8 * time, "platform_y": 16.0, "platform_z": 0.0})
    _save_scenario(root, "scenario_normal", normal_uav, normal_platform)

    loss_platform = pd.DataFrame({"time": time, "platform_x": 45.0 + 0.5 * time, "platform_y": 95.0 - 0.5 * time, "platform_z": 0.0})
    _save_scenario(root, "scenario_tracking_loss", normal_uav, loss_platform)

    fast_uav = pd.DataFrame({"time": time, "uav_x": 0.4 * time**2 + 4.0 * time, "uav_y": 12.0 * np.sin(time / 2.0), "uav_z": 35.0 - 0.2 * time})
    _save_scenario(root, "scenario_prediction_limit", fast_uav, normal_platform)

    switch_uav = pd.DataFrame(
        {
            "time": time,
            "uav_x": np.where(time < 15.0, 2.0 * time, 30.0 + 20.0 * (time - 15.0)),
            "uav_y": np.where(time < 15.0, 6.0 * np.sin(time / 4.0), 3.0 * np.sin(time / 14.0)),
            "uav_z": np.where(time < 15.0, 30.0 - 0.4 * time, 45.0 + 0.1 * time),
        }
    )
    _save_scenario(root, "scenario_type_switch", switch_uav, normal_platform)

