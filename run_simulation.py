from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from app.core.constraints import get_uav_parameters
from app.core.export import export_results
from app.core.guidance_model import run_guidance_simulation
from app.core.metrics import calculate_metrics
from app.core.preprocessing import merge_real_trajectories
from app.core.type_classifier_model import load_centroid_model
from app.core.uav_type_identifier import load_reference_features
from app.data.dataset_loader import read_table


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run UAV trajectory prediction and guidance simulation")
    parser.add_argument("--uav-data", required=True, help="CSV/Excel with time,uav_x,uav_y,uav_z")
    parser.add_argument("--platform-data", required=True, help="CSV/Excel with time,platform_x,platform_y,platform_z")
    parser.add_argument("--reference-features", default="datasets/reference/reference_trajectory_features.csv")
    parser.add_argument("--model-path", default="models/uav_type_centroid_model_xlarge_balanced.json")
    parser.add_argument("--uav-types", default="datasets/uav_types.csv")
    parser.add_argument("--type-detection-method", default="centroid_model", choices=["centroid_model", "nearest", "knn", "centroid"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--manual-uav-type", default=None, help="type_code override, for example fixed_wing")
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--measurement-smoothing-alpha", type=float, default=1.0)
    parser.add_argument("--type-detection-interval-steps", type=int, default=10)
    parser.add_argument("--type-switch-confirmation-count", type=int, default=3)
    parser.add_argument("--disable-type-stabilization", action="store_true")
    parser.add_argument("--visualization-downsample-step", type=int, default=1)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--output", required=True, help="Output CSV/XLSX path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parent
    uav_types_path = project_root / args.uav_types
    reference_path = project_root / args.reference_features
    uses_centroid_model = args.type_detection_method == "centroid_model"

    if not reference_path.exists() and args.manual_uav_type is None and not uses_centroid_model:
        raise FileNotFoundError(f"Reference features not found: {reference_path}")

    reference_df = pd.DataFrame() if uses_centroid_model else load_reference_features(str(reference_path)) if reference_path.exists() else pd.DataFrame()
    centroid_model = load_centroid_model(project_root / args.model_path) if uses_centroid_model and args.manual_uav_type is None else None
    uav_types_df = pd.read_csv(uav_types_path)
    dt_source = args.manual_uav_type or str(uav_types_df["type_code"].iloc[0])
    params = get_uav_parameters(uav_types_path, dt_source)
    uav_df = read_table(args.uav_data)
    platform_df = read_table(args.platform_data)
    unified = merge_real_trajectories(uav_df, platform_df, dt=args.dt or params.dt, uav_type="auto")
    results = run_guidance_simulation(
        unified,
        reference_df,
        uav_types_df,
        method=args.type_detection_method,
        k=args.k,
        manual_uav_type=args.manual_uav_type,
        confidence_threshold=args.confidence_threshold,
        type_detection_interval_steps=args.type_detection_interval_steps,
        type_switch_confirmation_count=args.type_switch_confirmation_count,
        disable_type_stabilization=args.disable_type_stabilization,
        measurement_smoothing_alpha=args.measurement_smoothing_alpha,
        centroid_model=centroid_model,
    )
    output = export_results(results, args.output)
    metrics = calculate_metrics(results)
    print(f"Results saved: {output}")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
