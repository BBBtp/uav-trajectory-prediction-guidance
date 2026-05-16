from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _safe_name(name: str) -> str:
    return (
        name.replace("\\", "/")
        .strip("/")
        .replace("/", "__")
        .replace(" ", "_")
        .replace("[", "")
        .replace("]", "")
    )


def extract_csv_samples(archive_path: str | Path, output_dir: str | Path, contains: str = "", limit: int = 3) -> list[Path]:
    archive = Path(archive_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    needle = contains.lower()
    extracted: list[Path] = []
    with ZipFile(archive) as zip_file:
        names = [
            item.filename
            for item in zip_file.infolist()
            if not item.is_dir() and item.filename.lower().endswith(".csv") and needle in item.filename.lower()
        ]
        for name in names[:limit]:
            target = output / _safe_name(name)
            target.write_bytes(zip_file.read(name))
            extracted.append(target)
    if not extracted:
        raise ValueError(f"No CSV files matched '{contains}' in {archive}")
    return extracted


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract selected CSV samples from a dataset ZIP archive")
    parser.add_argument("--archive", required=True, help="Path to ZIP archive")
    parser.add_argument("--output-dir", default="datasets/processed/real_samples")
    parser.add_argument("--contains", default="", help="Only extract CSV paths containing this text, for example GPS or Grouped flights")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    files = extract_csv_samples(args.archive, args.output_dir, args.contains, args.limit)
    for file_path in files:
        print(file_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
