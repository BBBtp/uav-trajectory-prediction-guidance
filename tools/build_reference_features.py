from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.reference_feature_builder import build_reference_features


def main() -> int:
    parser = argparse.ArgumentParser(description="Формирование эталонных признаков типов БПЛА")
    parser.add_argument("--input", required=True, help="Файл или папка с реальными траекториями")
    parser.add_argument("--output", required=True, help="CSV для reference_trajectory_features.csv")
    parser.add_argument("--source-dataset", required=True, help="UAV-SEAD, DroneTracking или Custom")
    parser.add_argument("--uav-type", required=True, help="type_code, например multirotor")
    parser.add_argument("--source-mode", default="real", choices=["real", "demo", "expert"])
    parser.add_argument("--window-size", type=int, default=50)
    parser.add_argument("--step-size", type=int, default=10)
    args = parser.parse_args()
    result = build_reference_features(
        args.input,
        args.output,
        window_size=args.window_size,
        step_size=args.step_size,
        source_dataset=args.source_dataset,
        uav_type=args.uav_type,
        source_mode=args.source_mode,
    )
    print(f"Сформировано эталонных окон: {len(result)}")
    print(f"Сохранено: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
