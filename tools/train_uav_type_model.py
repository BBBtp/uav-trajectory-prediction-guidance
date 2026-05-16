from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.feature_extractor import FEATURE_COLUMNS, extract_motion_features
from app.core.reference_feature_builder import _iter_input_files, _load_uav_trajectory
from app.core.type_classifier_model import save_centroid_model, train_centroid_model


def _parse_labeled_input(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use LABEL=PATH, for example multirotor=datasets/raw/uav")
    label, path = value.split("=", 1)
    label = label.strip()
    if not label:
        raise argparse.ArgumentTypeError("Label must not be empty")
    return label, Path(path.strip())


def build_training_features(
    labeled_inputs: list[tuple[str, Path]],
    window_size: int,
    step_size: int,
    source_dataset: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for uav_type, input_path in labeled_inputs:
        for file_path in _iter_input_files(input_path):
            try:
                trajectory = _load_uav_trajectory(file_path, source_dataset).sort_values("time")
            except Exception as exc:
                print(f"Skipped {file_path}: {exc}")
                continue
            for start in range(0, max(len(trajectory) - window_size + 1, 0), step_size):
                window = trajectory.iloc[start : start + window_size]
                features = extract_motion_features(window)
                if not features:
                    continue
                rows.append(
                    {
                        "uav_type": uav_type,
                        "source_dataset": source_dataset,
                        "flight_id": file_path.stem,
                        "window_start_time": float(window["time"].iloc[0]),
                        "window_end_time": float(window["time"].iloc[-1]),
                        **features,
                    }
                )
    if not rows:
        raise ValueError("No training windows were built")
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a three-type UAV classifier from real trajectory datasets")
    parser.add_argument(
        "--input",
        action="append",
        type=_parse_labeled_input,
        required=True,
        help="Labeled input in LABEL=PATH format. Repeat for multirotor, fixed_wing, high_speed.",
    )
    parser.add_argument("--output-model", default="models/uav_type_centroid_model.json")
    parser.add_argument("--output-features", default="datasets/reference/training_features_three_types.csv")
    parser.add_argument("--source-dataset", default="LocalReal")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--step-size", type=int, default=10)
    args = parser.parse_args()

    features = build_training_features(args.input, args.window_size, args.step_size, args.source_dataset)
    labels = sorted(features["uav_type"].astype(str).unique().tolist())
    if labels != ["fixed_wing", "high_speed", "multirotor"]:
        print(f"Warning: expected fixed_wing, high_speed, multirotor; got {labels}")

    features_output = Path(args.output_features)
    features_output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(features_output, index=False)

    model = train_centroid_model(features)
    model_output = save_centroid_model(model, args.output_model)

    print(f"Training windows: {len(features)}")
    print("Class counts:")
    for label, count in model.counts.items():
        print(f"  {label}: {count}")
    print(f"Features saved: {features_output}")
    print(f"Model saved: {model_output}")
    print("Feature columns:")
    print(",".join(FEATURE_COLUMNS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
