from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = PROJECT_ROOT / "datasets" / "dataset_sources.csv"
HF_API_URL = "https://huggingface.co/api/datasets/aykutkabaoglu/uav-flight-anomaly-dataset"
HF_RESOLVE_URL = "https://huggingface.co/datasets/aykutkabaoglu/uav-flight-anomaly-dataset/resolve/main/{path}"


def read_sources() -> dict[str, dict[str, str]]:
    with SOURCES_PATH.open(encoding="utf-8", newline="") as file:
        return {row["dataset_id"]: row for row in csv.DictReader(file)}


def download_url(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "uav-trajectory-desktop/1.0"})
    with urlopen(request) as response, output_path.open("wb") as file:
        total = int(response.headers.get("Content-Length", "0") or 0)
        done = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            file.write(chunk)
            done += len(chunk)
            if total:
                percent = done / total * 100.0
                print(f"\r{output_path.name}: {percent:5.1f}%", end="")
        print()


def list_sources(sources: dict[str, dict[str, str]]) -> None:
    for dataset_id, source in sources.items():
        print(f"{dataset_id}: {source['name']}")
        print(f"  source: {source['source_url']}")
        print(f"  path:   {source['expected_path']}")
        print(f"  size:   {source['size_note']}")


def download_huggingface_dataset(target_dir: Path, limit_files: int | None) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(HF_API_URL, headers={"User-Agent": "uav-trajectory-desktop/1.0"})) as response:
        metadata = json.loads(response.read().decode("utf-8"))
    siblings = metadata.get("siblings", [])
    files = [item["rfilename"] for item in siblings if item.get("rfilename") and not item["rfilename"].endswith(".gitattributes")]
    if limit_files is not None:
        files = files[:limit_files]
    for remote_path in files:
        encoded = quote(remote_path)
        output_path = target_dir / remote_path
        print(f"Downloading {remote_path}")
        download_url(HF_RESOLVE_URL.format(path=encoded), output_path)


def download_dataset(dataset_id: str, sources: dict[str, dict[str, str]], limit_files: int | None) -> None:
    if dataset_id not in sources:
        raise SystemExit(f"Неизвестный dataset_id: {dataset_id}")
    source = sources[dataset_id]
    target_dir = PROJECT_ROOT / source["expected_path"]
    target_dir.mkdir(parents=True, exist_ok=True)
    if dataset_id == "uav_sead":
        download_huggingface_dataset(target_dir, limit_files)
        return
    download = source["download_url"].strip()
    if not download:
        raise SystemExit(f"Для {dataset_id} не указан прямой download_url")
    suffix = ".zip" if dataset_id != "sheffield_uav" else ".zip"
    output_path = target_dir / f"{dataset_id}{suffix}"
    print(f"Источник: {source['source_url']}")
    print(f"Скачивание в: {output_path}")
    download_url(download, output_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Загрузка реальных датасетов проекта")
    parser.add_argument("--list", action="store_true", help="Показать зарегистрированные источники")
    parser.add_argument("--dataset", choices=["uav_sead", "pneuma", "drone_tracking", "sheffield_uav"], help="Скачать выбранный датасет")
    parser.add_argument("--limit-files", type=int, default=None, help="Ограничить число файлов при загрузке UAV-SEAD с Hugging Face")
    args = parser.parse_args()
    sources = read_sources()
    if args.list or not args.dataset:
        list_sources(sources)
    if args.dataset:
        download_dataset(args.dataset, sources, args.limit_files)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

