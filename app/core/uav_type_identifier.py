from __future__ import annotations

import numpy as np
import pandas as pd

from app.core.feature_extractor import FEATURE_COLUMNS


class FeatureScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, values) -> "FeatureScaler":
        array = np.asarray(values, dtype=float)
        self.mean_ = array.mean(axis=0)
        self.scale_ = array.std(axis=0)
        self.scale_[self.scale_ == 0.0] = 1.0
        return self

    def transform(self, values) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler is not fitted")
        return (np.asarray(values, dtype=float) - self.mean_) / self.scale_


def load_reference_features(path: str) -> pd.DataFrame:
    reference_df = pd.read_csv(path)
    if reference_df.empty:
        raise ValueError("Эталонная база признаков пуста")
    if "source_mode" not in reference_df.columns:
        reference_df["source_mode"] = "real"
    missing = {"reference_id", "uav_type", *FEATURE_COLUMNS} - set(reference_df.columns)
    if missing:
        raise ValueError(f"В reference_trajectory_features.csv отсутствуют колонки: {sorted(missing)}")
    return reference_df


def fit_feature_scaler(reference_df: pd.DataFrame) -> FeatureScaler:
    scaler = FeatureScaler()
    scaler.fit(reference_df[FEATURE_COLUMNS].astype(float))
    return scaler


def _similarity(distance: float) -> float:
    return float(1.0 / (1.0 + max(distance, 0.0)))


def _prepare_current(current_features: dict[str, float], scaler: FeatureScaler) -> np.ndarray:
    missing = [name for name in FEATURE_COLUMNS if name not in current_features]
    if missing:
        raise ValueError(f"В текущем векторе признаков отсутствуют: {missing}")
    current_df = pd.DataFrame([{name: current_features[name] for name in FEATURE_COLUMNS}])
    return scaler.transform(current_df)[0]


def detect_uav_type(
    current_features: dict[str, float],
    reference_df: pd.DataFrame,
    method: str = "knn",
    k: int = 5,
) -> dict[str, object]:
    """Определяет тип БПЛА по сходству текущих признаков с эталонами."""
    if reference_df.empty:
        raise ValueError("Нельзя определить тип БПЛА без эталонной базы признаков")
    if method not in {"nearest", "knn", "centroid"}:
        raise ValueError("method должен быть nearest, knn или centroid")
    scaler = fit_feature_scaler(reference_df)
    reference_scaled = scaler.transform(reference_df[FEATURE_COLUMNS].astype(float))
    current_scaled = _prepare_current(current_features, scaler)
    distances = np.linalg.norm(reference_scaled - current_scaled, axis=1)
    nearest_index = int(np.argmin(distances))
    nearest_row = reference_df.iloc[nearest_index]
    nearest_reference_id = str(nearest_row["reference_id"])

    nearest_reference_type = str(nearest_row["uav_type"])
    reference_source_mode = str(nearest_row.get("source_mode", "real"))

    if method == "nearest":
        detected_type = str(nearest_row["uav_type"])
        confidence = 1.0
        selected_distance = float(distances[nearest_index])
        neighbor_rows = reference_df.iloc[[nearest_index]].copy()
    elif method == "centroid":
        centroid_distances = {}
        for uav_type, group in reference_df.groupby("uav_type"):
            centroid = scaler.transform(group[FEATURE_COLUMNS].astype(float)).mean(axis=0)
            centroid_distances[str(uav_type)] = float(np.linalg.norm(centroid - current_scaled))
        detected_type = min(centroid_distances, key=centroid_distances.get)
        selected_distance = centroid_distances[detected_type]
        confidence = _similarity(selected_distance)
        neighbor_rows = reference_df.iloc[[nearest_index]].copy()
    else:
        k = max(1, min(int(k), len(reference_df)))
        nearest_indices = np.argsort(distances)[:k]
        neighbor_rows = reference_df.iloc[nearest_indices].copy()
        counts = neighbor_rows["uav_type"].astype(str).value_counts()
        detected_type = str(counts.index[0])
        confidence = float(counts.iloc[0] / k)
        type_distances = distances[nearest_indices][neighbor_rows["uav_type"].astype(str).to_numpy() == detected_type]
        selected_distance = float(np.mean(type_distances)) if len(type_distances) else float(distances[nearest_index])

    neighbor_rows["distance"] = distances[neighbor_rows.index]
    neighbor_rows["similarity_score"] = neighbor_rows["distance"].apply(_similarity)
    if "source_mode" not in neighbor_rows.columns:
        neighbor_rows["source_mode"] = "real"
    return {
        "detected_uav_type": detected_type,
        "type_confidence": confidence,
        "nearest_reference_id": nearest_reference_id,
        "nearest_reference_type": nearest_reference_type,
        "reference_source_mode": reference_source_mode,
        "similarity_score": _similarity(selected_distance),
        "method": method,
        "top_k_references": neighbor_rows[
            ["reference_id", "source_dataset", "source_mode", "flight_id", "uav_type", "distance", "similarity_score"]
        ].to_dict("records"),
        "neighbors": neighbor_rows[
            ["reference_id", "source_dataset", "source_mode", "flight_id", "uav_type", "distance", "similarity_score"]
        ].to_dict("records"),
    }
