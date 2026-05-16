from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pandas as pd

from app.core.feature_extractor import FEATURE_COLUMNS, extract_motion_features
from app.core.preprocessing import normalize_time
from app.data.dataset_adapters.drone_tracking_adapter import load_drone_tracking
from app.data.dataset_adapters.uav_sead_adapter import load_uav_sead
from app.data.dataset_loader import find_tabular_files, read_table


REFERENCE_COLUMNS = [
    "reference_id",
    "source_dataset",
    "source_mode",
    "flight_id",
    "uav_type",
    "window_start_time",
    "window_end_time",
    *FEATURE_COLUMNS,
]


def _iter_input_files(input_paths) -> list[Path]:
    if isinstance(input_paths, (str, Path)):
        input_paths = [input_paths]
    files: list[Path] = []
    for item in input_paths:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.ulg")))
            files.extend(find_tabular_files(path))
        elif path.exists():
            files.append(path)
    return files


def _load_uav_trajectory(path: Path, source_dataset: str) -> pd.DataFrame:
    lowered = source_dataset.lower()
    if path.suffix.lower() == ".ulg" or "uav-sead" in lowered or "uav_sead" in lowered:
        return load_uav_sead(path)
    if "drone" in lowered:
        return load_drone_tracking(path)

    raw = read_table(path)
    required = {"time", "uav_x", "uav_y", "uav_z"}
    if required.issubset(raw.columns):
        return normalize_time(raw[["time", "uav_x", "uav_y", "uav_z"]].dropna())

    # Many real flight-log CSV exports use position_x/y/z or GPS columns instead
    # of the already-unified project names. Reuse the UAV-SEAD adapter as a
    # tolerant trajectory normalizer for those files.
    adapted = load_uav_sead(path)
    return normalize_time(adapted[["time", "uav_x", "uav_y", "uav_z"]].dropna())


def build_reference_features(
    input_paths,
    output_path: str | Path,
    window_size: int,
    step_size: int,
    source_dataset: str = "Custom",
    uav_type: str = "multirotor",
    source_mode: str = "real",
) -> pd.DataFrame:
    """Build a compact reference-feature base from real UAV trajectories."""
    if window_size < 4:
        raise ValueError("window_size must be at least 4")
    if step_size < 1:
        raise ValueError("step_size must be positive")
    rows: list[dict[str, object]] = []
    for file_path in _iter_input_files(input_paths):
        try:
            trajectory = _load_uav_trajectory(file_path, source_dataset).sort_values("time")
        except Exception as exc:
            print(f"Skipped {file_path}: {exc}")
            continue
        flight_id = file_path.stem
        for start in range(0, max(len(trajectory) - window_size + 1, 0), step_size):
            window = trajectory.iloc[start : start + window_size]
            features = extract_motion_features(window)
            if not features:
                continue
            rows.append(
                {
                    "reference_id": f"ref_{uuid4().hex[:10]}",
                    "source_dataset": source_dataset,
                    "source_mode": source_mode,
                    "flight_id": flight_id,
                    "uav_type": uav_type,
                    "window_start_time": float(window["time"].iloc[0]),
                    "window_end_time": float(window["time"].iloc[-1]),
                    **features,
                }
            )
    if not rows:
        raise ValueError("No reference feature windows were built")
    result = pd.DataFrame(rows, columns=REFERENCE_COLUMNS)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result
