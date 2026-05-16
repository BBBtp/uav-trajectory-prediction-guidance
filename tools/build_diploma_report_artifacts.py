from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.metrics import calculate_metrics

SCENARIO_DIR = ROOT / "datasets" / "processed" / "diploma_scenarios"
SIM_DIR = ROOT / "results" / "simulations"
REPORT_DIR = ROOT / "results" / "diploma_report"
FIGURE_DIR = REPORT_DIR / "figures"


def _write_multirotor_classification_scenario() -> tuple[Path, Path]:
    time = np.arange(0.0, 120.0, 0.1)
    heading = np.floor(time / 1.400889681008421) * 2.356194490192345
    speed = 1.7136632671569008
    uav = pd.DataFrame(
        {
            "time": time,
            "uav_x": np.cumsum(speed * np.cos(heading) * 0.1),
            "uav_y": np.cumsum(speed * np.sin(heading) * 0.1),
            "uav_z": 35.0 + 0.06626160535959746 * np.sign(np.sin(time / 1.1836798148995868)),
        }
    )
    platform = pd.DataFrame(
        {
            "time": time,
            "platform_x": uav["uav_x"] + 45.0,
            "platform_y": uav["uav_y"] - 12.0,
            "platform_z": uav["uav_z"] - 28.0,
        }
    )
    uav_path = SCENARIO_DIR / "diploma_multirotor_classification_uav.csv"
    platform_path = SCENARIO_DIR / "diploma_multirotor_classification_platform.csv"
    uav.to_csv(uav_path, index=False)
    platform.to_csv(platform_path, index=False)
    return uav_path, platform_path


def _dominant(values: pd.Series) -> tuple[str, int, float]:
    counts = values.value_counts(dropna=False)
    label = str(counts.index[0])
    count = int(counts.iloc[0])
    return label, count, float(count / len(values) * 100.0)


def _classification_row(expected: str, result_path: Path) -> dict[str, object]:
    df = pd.read_csv(result_path)
    detected_ready = df[df["detected_uav_type"] != "unknown"]["detected_uav_type"]
    effective_ready = df[df["detected_uav_type"] != "unknown"]["effective_uav_type"]
    detected_label, detected_count, detected_percent = _dominant(detected_ready)
    effective_label, effective_count, effective_percent = _dominant(effective_ready)
    return {
        "expected_type": expected,
        "result_file": str(result_path.relative_to(ROOT)),
        "total_rows": int(len(df)),
        "classified_rows": int(len(detected_ready)),
        "dominant_detected_type": detected_label,
        "dominant_detected_rows": detected_count,
        "dominant_detected_percent": round(detected_percent, 2),
        "dominant_effective_type": effective_label,
        "dominant_effective_rows": effective_count,
        "dominant_effective_percent": round(effective_percent, 2),
        "mean_confidence": round(float(df["type_confidence"].mean()), 3),
        "is_correct": detected_label == expected,
    }


def _diagnostic_row(name: str, result_path: Path) -> dict[str, object]:
    df = pd.read_csv(result_path)
    metrics = calculate_metrics(df)
    return {
        "scenario": name,
        "result_file": str(result_path.relative_to(ROOT)),
        "tracking_time_percent": round(float(metrics["tracking_time_percent"]), 2),
        "tracking_losses": int(metrics["tracking_losses"]),
        "mean_distance_m": round(float(metrics["mean_distance"]), 2),
        "mean_azimuth_error_deg": round(float(metrics["mean_azimuth_error"]), 2),
        "mean_elevation_error_deg": round(float(metrics["mean_elevation_error"]), 2),
        "prediction_limited_count": int(metrics["prediction_limited_count"]),
        "speed_limit_violations": int(metrics["speed_limit_violations"]),
        "acceleration_limit_violations": int(metrics["acceleration_limit_violations"]),
        "azimuth_saturation_count": int(metrics["u_azimuth_saturation_count"]),
        "elevation_saturation_count": int(metrics["u_elevation_saturation_count"]),
    }


def _save_markdown_table(df: pd.DataFrame, path: Path, title: str) -> None:
    columns = list(df.columns)
    lines = [f"# {title}", "", "| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in df.astype(str).itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "/") for value in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_tracking(result_path: Path, output_path: Path, title: str) -> None:
    df = pd.read_csv(result_path)
    sample = df.iloc[:: max(len(df) // 600, 1)]
    plt.figure(figsize=(10, 6))
    plt.plot(sample["uav_x"], sample["uav_y"], label="Measured UAV trajectory", linewidth=2.2)
    plt.plot(sample["platform_x"], sample["platform_y"], label="Platform trajectory", linewidth=2.0)
    plt.scatter(sample["predicted_x"], sample["predicted_y"], s=8, alpha=0.55, label="Predicted UAV positions")
    plt.title(title)
    plt.xlabel("X, m")
    plt.ylabel("Y, m")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> int:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _write_multirotor_classification_scenario()

    classification_cases = {
        "multirotor": SIM_DIR / "diploma_multirotor_classification_centroid_model.csv",
        "fixed_wing": SIM_DIR / "diploma_fixed_wing_centroid_model.csv",
        "high_speed": SIM_DIR / "diploma_high_speed_centroid_model.csv",
    }
    classification = pd.DataFrame(
        [_classification_row(expected, path) for expected, path in classification_cases.items()]
    )
    classification.to_csv(REPORT_DIR / "main_classification_table.csv", index=False)
    _save_markdown_table(classification, REPORT_DIR / "main_classification_table.md", "Main Classification Results")

    diagnostics_cases = {
        "multirotor_classification_stress": SIM_DIR / "diploma_multirotor_classification_centroid_model.csv",
        "fixed_wing_clean_tracking": SIM_DIR / "diploma_fixed_wing_centroid_model.csv",
        "high_speed_stress": SIM_DIR / "diploma_high_speed_centroid_model.csv",
        "speedybee_real_smoothed": SIM_DIR / "speedybee_lap001_smoothed_follow_manual_fixed_wing.csv",
    }
    diagnostics = pd.DataFrame([_diagnostic_row(name, path) for name, path in diagnostics_cases.items()])
    diagnostics.to_csv(REPORT_DIR / "diagnostics_table.csv", index=False)
    _save_markdown_table(diagnostics, REPORT_DIR / "diagnostics_table.md", "Diagnostics Results")

    _plot_tracking(
        SIM_DIR / "diploma_fixed_wing_centroid_model.csv",
        FIGURE_DIR / "fixed_wing_tracking_xy.png",
        "Fixed-wing tracking scenario",
    )
    _plot_tracking(
        SIM_DIR / "speedybee_lap001_smoothed_follow_manual_fixed_wing.csv",
        FIGURE_DIR / "speedybee_smoothed_tracking_xy.png",
        "Smoothed real Speedybee tracking scenario",
    )
    print(REPORT_DIR / "main_classification_table.csv")
    print(REPORT_DIR / "diagnostics_table.csv")
    print(FIGURE_DIR / "fixed_wing_tracking_xy.png")
    print(FIGURE_DIR / "speedybee_smoothed_tracking_xy.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
