from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.feature_extractor import FEATURE_COLUMNS


@dataclass(frozen=True)
class CentroidModel:
    labels: list[str]
    mean: list[float]
    scale: list[float]
    centroids: dict[str, list[float]]
    counts: dict[str, int]


def _feature_matrix(features_df: pd.DataFrame) -> np.ndarray:
    missing = set(FEATURE_COLUMNS) - set(features_df.columns)
    if missing:
        raise ValueError(f"Training features are missing columns: {sorted(missing)}")
    return features_df[FEATURE_COLUMNS].astype(float).to_numpy()


def train_centroid_model(features_df: pd.DataFrame, label_column: str = "uav_type") -> CentroidModel:
    if label_column not in features_df.columns:
        raise ValueError(f"Training features are missing label column: {label_column}")
    labels = sorted(features_df[label_column].dropna().astype(str).unique().tolist())
    if len(labels) < 2:
        raise ValueError("At least two UAV types are required for training")
    matrix = _feature_matrix(features_df)
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale == 0.0] = 1.0
    scaled = (matrix - mean) / scale
    centroids: dict[str, list[float]] = {}
    counts: dict[str, int] = {}
    type_values = features_df[label_column].astype(str).to_numpy()
    for label in labels:
        mask = type_values == label
        centroids[label] = scaled[mask].mean(axis=0).astype(float).tolist()
        counts[label] = int(mask.sum())
    return CentroidModel(
        labels=labels,
        mean=mean.astype(float).tolist(),
        scale=scale.astype(float).tolist(),
        centroids=centroids,
        counts=counts,
    )


def save_centroid_model(model: CentroidModel, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "centroid",
        "feature_columns": FEATURE_COLUMNS,
        "labels": model.labels,
        "mean": model.mean,
        "scale": model.scale,
        "centroids": model.centroids,
        "counts": model.counts,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def load_centroid_model(path: str | Path) -> CentroidModel:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("model_type") != "centroid":
        raise ValueError("Unsupported model type")
    if payload.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Model feature columns do not match the current extractor")
    return CentroidModel(
        labels=list(payload["labels"]),
        mean=list(payload["mean"]),
        scale=list(payload["scale"]),
        centroids={str(key): list(value) for key, value in payload["centroids"].items()},
        counts={str(key): int(value) for key, value in payload["counts"].items()},
    )


def predict_centroid_model(model: CentroidModel, features: dict[str, float]) -> dict[str, object]:
    missing = [name for name in FEATURE_COLUMNS if name not in features]
    if missing:
        raise ValueError(f"Current feature vector is missing: {missing}")
    vector = np.array([float(features[name]) for name in FEATURE_COLUMNS], dtype=float)
    mean = np.array(model.mean, dtype=float)
    scale = np.array(model.scale, dtype=float)
    scaled = (vector - mean) / scale
    distances = {
        label: float(np.linalg.norm(scaled - np.array(centroid, dtype=float)))
        for label, centroid in model.centroids.items()
    }
    predicted = min(distances, key=distances.get)
    similarity = {label: float(1.0 / (1.0 + distance)) for label, distance in distances.items()}
    total_similarity = sum(similarity.values()) or 1.0
    probabilities = {label: value / total_similarity for label, value in similarity.items()}
    return {
        "detected_uav_type": predicted,
        "type_confidence": float(probabilities[predicted]),
        "distances": distances,
        "probabilities": probabilities,
    }
