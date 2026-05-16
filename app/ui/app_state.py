from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class AppState:
    uav_df: pd.DataFrame | None = None
    platform_df: pd.DataFrame | None = None
    unified_df: pd.DataFrame | None = None
    results_df: pd.DataFrame | None = None
    reference_df: pd.DataFrame | None = None
    model_path: str = "models/uav_type_centroid_model_xlarge_balanced.json"
    metrics: dict[str, float | int] = field(default_factory=dict)
    uav_type_id: int = 1
    detected_uav_type: str = "unknown"
    detection_method: str = "knn"
    detection_k: int = 5
    confidence_threshold: float = 0.34
    measurement_smoothing_alpha: float = 1.0
    type_detection_interval_steps: int = 10
    type_switch_confirmation_count: int = 2
    disable_type_stabilization: bool = False
    manual_override_enabled: bool = False
    manual_uav_type: str = "multirotor"
    nearest_neighbors: list[dict[str, object]] = field(default_factory=list)
