from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.core.preprocessing import calculate_motion_angles, latlon_to_enu
from app.data.dataset_loader import read_table


def save_mapping(mapping: dict[str, str], path: str | Path) -> None:
    Path(path).write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")


def load_mapping(path: str | Path) -> dict[str, str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def adapt_generic_csv(
    path: str | Path,
    mapping: dict[str, str],
    mode: str,
    convert_latlon: bool = False,
) -> pd.DataFrame:
    """Приводит произвольный CSV/Excel к формату БПЛА или платформы по маппингу колонок."""
    raw = read_table(path)
    if not mapping:
        raise ValueError("Не задано сопоставление колонок")
    renamed = {}
    for source, target in mapping.items():
        if source not in raw.columns:
            raise ValueError(f"Колонка {source} не найдена в исходном файле")
        renamed[target] = raw[source]
    df = pd.DataFrame(renamed)
    if convert_latlon:
        if mode == "uav":
            df = latlon_to_enu(df, "latitude", "longitude", "altitude", x_col="uav_x", y_col="uav_y", z_col="uav_z")
        else:
            df = latlon_to_enu(
                df,
                "latitude",
                "longitude",
                "altitude" if "altitude" in df.columns else None,
                x_col="platform_x",
                y_col="platform_y",
                z_col="platform_z",
            )
    if mode == "uav":
        if "current_azimuth" not in df.columns or "current_elevation" not in df.columns:
            df = calculate_motion_angles(df, "uav_x", "uav_y", "uav_z")
        return df[["time", "uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"]]
    if mode == "platform":
        if "platform_z" not in df.columns:
            df["platform_z"] = 0.0
        return df[["time", "platform_x", "platform_y", "platform_z"]]
    raise ValueError("mode должен быть 'uav' или 'platform'")

