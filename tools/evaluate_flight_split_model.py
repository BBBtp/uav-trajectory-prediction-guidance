from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.feature_extractor import FEATURE_COLUMNS
from app.core.type_classifier_model import predict_centroid_model, save_centroid_model, train_centroid_model


def _group_id(df: pd.DataFrame) -> pd.Series:
    return df["source_dataset"].astype(str) + "::" + df["flight_id"].astype(str)


def split_by_flight_id(df: pd.DataFrame, test_fraction: float, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    required = {"uav_type", "source_dataset", "flight_id", *FEATURE_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input features are missing columns: {sorted(missing)}")

    work = df.copy()
    work["split_group_id"] = _group_id(work)
    train_groups: set[str] = set()
    test_groups: set[str] = set()

    for label, group in work.groupby("uav_type"):
        groups = pd.Series(group["split_group_id"].unique()).sample(frac=1.0, random_state=random_state).tolist()
        test_count = max(1, round(len(groups) * test_fraction))
        test_for_label = set(groups[:test_count])
        train_for_label = set(groups[test_count:])
        if not train_for_label:
            raise ValueError(f"Not enough flight_id groups for class {label}")
        train_groups.update(train_for_label)
        test_groups.update(test_for_label)

    train_df = work[work["split_group_id"].isin(train_groups)].drop(columns=["split_group_id"]).reset_index(drop=True)
    test_df = work[work["split_group_id"].isin(test_groups)].drop(columns=["split_group_id"]).reset_index(drop=True)
    return train_df, test_df


def evaluate_model(model, test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    rows = []
    for _, row in test_df.iterrows():
        prediction = predict_centroid_model(model, {name: float(row[name]) for name in FEATURE_COLUMNS})
        rows.append(
            {
                "uav_type": row["uav_type"],
                "predicted_uav_type": prediction["detected_uav_type"],
                "type_confidence": prediction["type_confidence"],
                "source_dataset": row["source_dataset"],
                "flight_id": row["flight_id"],
            }
        )
    predictions = pd.DataFrame(rows)
    accuracy = float((predictions["uav_type"] == predictions["predicted_uav_type"]).mean())
    class_accuracy = (
        predictions.assign(correct=predictions["uav_type"] == predictions["predicted_uav_type"])
        .groupby("uav_type")["correct"]
        .mean()
        .astype(float)
        .to_dict()
    )
    confusion = pd.crosstab(predictions["uav_type"], predictions["predicted_uav_type"])
    metrics = {
        "accuracy": accuracy,
        "class_accuracy": class_accuracy,
        "test_rows": int(len(test_df)),
        "test_flights": int(_group_id(test_df).nunique()),
        "train_rows": None,
        "train_flights": None,
        "confusion_matrix": confusion.to_dict(),
    }
    return predictions, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate UAV type model with a flight_id-based split")
    parser.add_argument("--input-features", default="datasets/reference/training_features_three_types_xlarge_balanced.csv")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-dir", default="results/model_validation")
    args = parser.parse_args()

    features = pd.read_csv(args.input_features)
    train_df, test_df = split_by_flight_id(features, args.test_fraction, args.random_state)
    model = train_centroid_model(train_df)
    predictions, metrics = evaluate_model(model, test_df)
    metrics["train_rows"] = int(len(train_df))
    metrics["train_flights"] = int(_group_id(train_df).nunique())
    metrics["train_class_rows"] = train_df["uav_type"].value_counts().sort_index().astype(int).to_dict()
    metrics["test_class_rows"] = test_df["uav_type"].value_counts().sort_index().astype(int).to_dict()
    metrics["train_class_flights"] = train_df.assign(split_group_id=_group_id(train_df)).groupby("uav_type")["split_group_id"].nunique().astype(int).to_dict()
    metrics["test_class_flights"] = test_df.assign(split_group_id=_group_id(test_df)).groupby("uav_type")["split_group_id"].nunique().astype(int).to_dict()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train_features.csv", index=False)
    test_df.to_csv(output_dir / "test_features.csv", index=False)
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    pd.crosstab(predictions["uav_type"], predictions["predicted_uav_type"]).to_csv(output_dir / "confusion_matrix.csv")
    save_centroid_model(model, output_dir / "uav_type_centroid_model_flight_split.json")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Train rows: {metrics['train_rows']}")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Train flights: {metrics['train_flights']}")
    print(f"Test flights: {metrics['test_flights']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("Class accuracy:")
    for label, value in metrics["class_accuracy"].items():
        print(f"  {label}: {value:.4f}")
    print(f"Saved validation artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
