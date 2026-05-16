from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "datasets" / "processed" / "diploma_scenarios"
REAL_DIR = ROOT / "datasets" / "processed" / "real_samples"


def _smooth_series(values: pd.Series, window: int = 9) -> pd.Series:
    return values.rolling(window=window, center=True, min_periods=1).median().rolling(
        window=window,
        center=True,
        min_periods=1,
    ).mean()


def _speed_stats(df: pd.DataFrame) -> dict[str, float]:
    dt = df["time"].diff()
    speed = np.sqrt(df["uav_x"].diff() ** 2 + df["uav_y"].diff() ** 2 + df["uav_z"].diff() ** 2) / dt
    speed = speed.replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "mean_speed": float(speed.mean()),
        "p95_speed": float(speed.quantile(0.95)),
        "max_speed": float(speed.max()),
    }


def smooth_speedybee() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = REAL_DIR / "speedybee_lap001_uav_clean.csv"
    uav = pd.read_csv(source).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    grid = np.arange(float(uav["time"].min()), float(uav["time"].max()), 0.2)
    smoothed = pd.DataFrame({"time": grid})
    for column in ["uav_x", "uav_y", "uav_z"]:
        smoothed[column] = np.interp(grid, uav["time"].to_numpy(), uav[column].to_numpy())
        smoothed[column] = _smooth_series(smoothed[column], window=9)
    smoothed["current_azimuth"] = np.rad2deg(
        np.arctan2(smoothed["uav_y"].diff().fillna(0.0), smoothed["uav_x"].diff().fillna(0.0))
    )
    horizontal = np.sqrt(smoothed["uav_x"].diff().fillna(0.0) ** 2 + smoothed["uav_y"].diff().fillna(0.0) ** 2)
    smoothed["current_elevation"] = np.rad2deg(np.arctan2(smoothed["uav_z"].diff().fillna(0.0), horizontal))
    smoothed.loc[0, ["current_azimuth", "current_elevation"]] = 0.0

    t = smoothed["time"].to_numpy()
    lag = 1.5
    sample_t = np.maximum(t - lag, t[0])
    platform = pd.DataFrame(
        {
            "time": smoothed["time"],
            "platform_x": np.interp(sample_t, t, smoothed["uav_x"].to_numpy()) + 60.0,
            "platform_y": np.interp(sample_t, t, smoothed["uav_y"].to_numpy()),
            "platform_z": np.maximum(0.0, np.interp(sample_t, t, smoothed["uav_z"].to_numpy()) - 15.0),
        }
    )
    smoothed.to_csv(REAL_DIR / "speedybee_lap001_uav_smoothed.csv", index=False)
    platform.to_csv(REAL_DIR / "speedybee_lap001_platform_smoothed_follow.csv", index=False)
    return smoothed, platform


def _follow_platform(uav: pd.DataFrame, lag: float, offset: tuple[float, float, float]) -> pd.DataFrame:
    t = uav["time"].to_numpy()
    sample_t = np.maximum(t - lag, t[0])
    ox, oy, oz = offset
    return pd.DataFrame(
        {
            "time": uav["time"],
            "platform_x": np.interp(sample_t, t, uav["uav_x"].to_numpy()) + ox,
            "platform_y": np.interp(sample_t, t, uav["uav_y"].to_numpy()) + oy,
            "platform_z": np.maximum(0.0, np.interp(sample_t, t, uav["uav_z"].to_numpy()) + oz),
        }
    )


def _save(name: str, uav: pd.DataFrame, platform: pd.DataFrame) -> dict[str, object]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    uav_path = OUTPUT_DIR / f"{name}_uav.csv"
    platform_path = OUTPUT_DIR / f"{name}_platform.csv"
    uav.to_csv(uav_path, index=False)
    platform.to_csv(platform_path, index=False)
    stats = _speed_stats(uav)
    return {
        "scenario": name,
        "uav_path": str(uav_path.relative_to(ROOT)),
        "platform_path": str(platform_path.relative_to(ROOT)),
        "rows": int(len(uav)),
        "duration": float(uav["time"].max() - uav["time"].min()),
        **stats,
    }


def generate_type_scenarios() -> pd.DataFrame:
    time = np.arange(0.0, 120.0, 0.1)

    multirotor_rng = np.random.default_rng(133)
    _ = multirotor_rng.choice(["square", "randomwalk", "loiter"])
    multirotor_heading = np.cumsum(multirotor_rng.normal(0.0, 0.9146463800333973, len(time)))
    multirotor_speed = np.clip(
        multirotor_rng.normal(2.0825472454788967, 5.033613039378136, len(time)),
        0.0,
        40.0,
    )
    multirotor = pd.DataFrame(
        {
            "time": time,
            "uav_x": np.cumsum(multirotor_speed * np.cos(multirotor_heading) * 0.1) + 0.8 * time,
            "uav_y": np.cumsum(multirotor_speed * np.sin(multirotor_heading) * 0.1),
            "uav_z": 35.0 + np.cumsum(multirotor_rng.normal(0.0, 0.17943691066771136, len(time))),
        }
    )
    fixed_wing = pd.DataFrame(
        {
            "time": time,
            "uav_x": 16.0 * time,
            "uav_y": 80.0 * np.sin(time / 24.0),
            "uav_z": 80.0 + 8.0 * np.sin(time / 35.0),
        }
    )
    rng = np.random.default_rng(249)
    high_speed_heading = np.cumsum(rng.normal(0.0, 0.761837431946879, len(time)))
    high_speed_speed = np.clip(rng.normal(44.495470058118634, 28.285746611993744, len(time)), 0.0, 90.0)
    high_speed = pd.DataFrame(
        {
            "time": time,
            "uav_x": np.cumsum(high_speed_speed * np.cos(high_speed_heading) * 0.1),
            "uav_y": np.cumsum(high_speed_speed * np.sin(high_speed_heading) * 0.1),
            "uav_z": 120.0 + np.cumsum(rng.normal(0.0, 0.01990781964607874, len(time))),
        }
    )

    scenarios = [
        ("diploma_multirotor", multirotor, 0.8, (45.0, -12.0, -28.0)),
        ("diploma_fixed_wing", fixed_wing, 1.5, (220.0, 0.0, -80.0)),
        ("diploma_high_speed", high_speed, 2.0, (650.0, 0.0, -120.0)),
    ]
    rows = []
    for name, uav, lag, offset in scenarios:
        platform = _follow_platform(uav, lag, offset)
        rows.append(_save(name, uav, platform))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_DIR / "scenario_summary.csv", index=False)
    return summary


def main() -> int:
    smoothed, platform = smooth_speedybee()
    summary = generate_type_scenarios()
    print("Smoothed Speedybee")
    print(_speed_stats(smoothed))
    print(REAL_DIR / "speedybee_lap001_uav_smoothed.csv")
    print(REAL_DIR / "speedybee_lap001_platform_smoothed_follow.csv")
    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
