from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.data.test_scenarios import generate_test_scenarios


def main() -> int:
    generate_test_scenarios(PROJECT_ROOT)
    print("Demo-сценарии сохранены в datasets/processed/test_scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

