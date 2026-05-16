from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.feature_extractor import FEATURE_COLUMNS, extract_motion_features
from app.core.type_classifier_model import save_centroid_model, train_centroid_model
from app.data.dataset_loader import read_table
from tools.audit_real_datasets import _clean_columns, _trajectory_from_sample


DEFAULT_CONTAINER_LABELS = {
    "Drone onboard multi-modal sensor dataset for complex outdoor scenarios.csv": "multirotor",
    "Real-Motor.zip": "multirotor",
    "Real-No_Fault.zip": "multirotor",
    "Real-Sensors.zip": "multirotor",
    "Holybro Pixhawk.zip": "fixed_wing",
    "alfa_processed.zip": "fixed_wing",
    "Speedybee DataSet.zip": "high_speed",
}


def _read_csv_from_zip(archive_path: Path, member: str) -> pd.DataFrame:
    with ZipFile(archive_path) as zip_file:
        data = zip_file.read(member)
    try:
        return _clean_columns(pd.read_csv(io.BytesIO(data), sep=None, engine="python"))
    except Exception:
        return _clean_columns(pd.read_csv(io.BytesIO(data)))


def _resolve_archive(container: str, archive_roots: list[Path]) -> Path:
    for root in archive_roots:
        candidate = root / container
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Archive not found for container {container}")


def _load_member_trajectory(row: pd.Series, archive_roots: list[Path]) -> pd.DataFrame:
    container = str(row["container"])
    member = str(row["member"])
    if container == "standalone":
        for root in archive_roots:
            candidate = root / member
            if candidate.exists():
                df = read_table(candidate)
                break
        else:
            raise FileNotFoundError(f"Standalone CSV not found: {member}")
    else:
        df = _read_csv_from_zip(_resolve_archive(container, archive_roots), member)
    trajectory, _cols = _trajectory_from_sample(df)
    if trajectory is None:
        raise ValueError(f"No trajectory columns found in {container}:{member}")
    return trajectory.sort_values("time")


def _iter_windows(trajectory: pd.DataFrame, window_size: int, step_size: int, max_windows: int | None):
    count = 0
    for start in range(0, max(len(trajectory) - window_size + 1, 0), step_size):
        yield trajectory.iloc[start : start + window_size]
        count += 1
        if max_windows is not None and count >= max_windows:
            return


def build_training_features(
    audit_paths: list[Path],
    archive_roots: list[Path],
    window_size: int,
    step_size: int,
    max_files_per_class: int,
    max_windows_per_file: int | None,
    max_window_speed: float,
) -> pd.DataFrame:
    audit = pd.concat([pd.read_csv(path) for path in audit_paths], ignore_index=True)
    audit = audit[audit["is_trajectory"] == True].copy()
    audit["uav_type"] = audit["container"].map(DEFAULT_CONTAINER_LABELS)
    audit = audit.dropna(subset=["uav_type"])
    audit = audit.sort_values(["uav_type", "p95_speed_m_s"], ascending=[True, False])

    selected = []
    for _label, group in audit.groupby("uav_type"):
        selected.append(group.head(max_files_per_class))
    selected_df = pd.concat(selected, ignore_index=True)

    rows: list[dict[str, object]] = []
    for _, row in selected_df.iterrows():
        uav_type = str(row["uav_type"])
        container = str(row["container"])
        member = str(row["member"])
        try:
            trajectory = _load_member_trajectory(row, archive_roots)
        except Exception as exc:
            print(f"Skipped {container}:{member}: {exc}")
            continue
        for window in _iter_windows(trajectory, window_size, step_size, max_windows_per_file):
            features = extract_motion_features(window)
            if not features:
                continue
            if float(features["max_speed"]) > max_window_speed:
                continue
            rows.append(
                {
                    "uav_type": uav_type,
                    "source_dataset": container,
                    "flight_id": Path(member).stem,
                    "window_start_time": float(window["time"].iloc[0]),
                    "window_end_time": float(window["time"].iloc[-1]),
                    **features,
                }
            )
    if not rows:
        raise ValueError("No training feature rows were built")
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build compact three-type training features from audited real datasets")
    parser.add_argument("--audit", action="append", required=True, help="Path to real_dataset_audit_details.csv")
    parser.add_argument("--archive-root", action="append", default=[str(PROJECT_ROOT.parent)], help="Directory containing source ZIP/CSV files")
    parser.add_argument("--output-features", default="datasets/reference/training_features_three_types.csv")
    parser.add_argument("--output-model", default="models/uav_type_centroid_model.json")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--step-size", type=int, default=10)
    parser.add_argument("--max-files-per-class", type=int, default=12)
    parser.add_argument("--max-windows-per-file", type=int, default=500)
    parser.add_argument("--max-window-speed", type=float, default=120.0)
    args = parser.parse_args()

    features = build_training_features(
        [Path(path) for path in args.audit],
        [Path(path) for path in args.archive_root],
        args.window_size,
        args.step_size,
        args.max_files_per_class,
        args.max_windows_per_file,
        args.max_window_speed,
    )
    output_features = Path(args.output_features)
    output_features.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_features, index=False)

    model = train_centroid_model(features)
    output_model = save_centroid_model(model, args.output_model)

    print(f"Training rows: {len(features)}")
    print("Class counts:")
    for label, count in model.counts.items():
        print(f"  {label}: {count}")
    print(f"Features saved: {output_features}")
    print(f"Model saved: {output_model}")
    print("Feature columns:")
    print(",".join(FEATURE_COLUMNS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
