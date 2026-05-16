from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.preprocessing import merge_real_trajectories
from app.data.dataset_loader import read_table


def main() -> int:
    parser = argparse.ArgumentParser(description="Подготовка processed-сценария из траекторий БПЛА и платформы")
    parser.add_argument("--uav-data", required=True)
    parser.add_argument("--platform-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--uav-type", default="auto")
    args = parser.parse_args()
    unified = merge_real_trajectories(read_table(args.uav_data), read_table(args.platform_data), args.dt, args.uav_type)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    unified.to_csv(output, index=False)
    print(f"Сохранено: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

