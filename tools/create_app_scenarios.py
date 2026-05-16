from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build_training_from_audit import _load_member_trajectory


OUTPUT_DIR = ROOT / "datasets" / "processed" / "app_scenarios"
ARCHIVE_ROOTS = [ROOT.parent]


def _normalize_trajectory(df: pd.DataFrame, dt: float = 0.1, max_duration: float = 120.0) -> pd.DataFrame:
    data = df[["time", "uav_x", "uav_y", "uav_z"]].dropna().sort_values("time").drop_duplicates("time").copy()
    data["time"] = data["time"] - float(data["time"].iloc[0])
    end = min(float(data["time"].max()), max_duration)
    grid = np.arange(0.0, end, dt)
    result = pd.DataFrame({"time": grid})
    for column in ["uav_x", "uav_y", "uav_z"]:
        values = np.interp(grid, data["time"].to_numpy(), data[column].to_numpy())
        result[column] = values - float(values[0])
    result["uav_z"] = result["uav_z"] - float(result["uav_z"].min()) + 35.0
    return result


def _follow_platform(uav: pd.DataFrame, lag: float, offset: tuple[float, float, float]) -> pd.DataFrame:
    time = uav["time"].to_numpy()
    sample_time = np.maximum(time - lag, time[0])
    ox, oy, oz = offset
    return pd.DataFrame(
        {
            "time": uav["time"],
            "platform_x": np.interp(sample_time, time, uav["uav_x"].to_numpy()) + ox,
            "platform_y": np.interp(sample_time, time, uav["uav_y"].to_numpy()) + oy,
            "platform_z": np.maximum(0.0, np.interp(sample_time, time, uav["uav_z"].to_numpy()) + oz),
        }
    )


def _smooth_platform(
    uav: pd.DataFrame,
    lag: float,
    offset: tuple[float, float, float],
    smooth_window: int,
) -> pd.DataFrame:
    time = uav["time"].to_numpy()
    sample_time = np.maximum(time - lag, time[0])
    ox, oy, oz = offset
    base_x = np.interp(sample_time, time, uav["uav_x"].to_numpy())
    base_y = np.interp(sample_time, time, uav["uav_y"].to_numpy())
    base_z = np.interp(sample_time, time, uav["uav_z"].to_numpy())
    platform = pd.DataFrame(
        {
            "time": uav["time"],
            "platform_x": base_x,
            "platform_y": base_y,
            "platform_z": base_z,
        }
    )
    for column in ["platform_x", "platform_y", "platform_z"]:
        platform[column] = platform[column].rolling(smooth_window, center=True, min_periods=1).mean()
    platform["platform_x"] = platform["platform_x"] + ox
    platform["platform_y"] = platform["platform_y"] + oy
    platform["platform_z"] = np.maximum(0.0, platform["platform_z"] + oz)
    return platform


def _linear_platform(uav: pd.DataFrame, offset: tuple[float, float, float], drift_scale: float = 0.85) -> pd.DataFrame:
    time = uav["time"].to_numpy()
    span = max(float(time[-1] - time[0]), 1.0)
    progress = (time - time[0]) / span
    start = uav[["uav_x", "uav_y", "uav_z"]].iloc[0].to_numpy(dtype=float)
    end = uav[["uav_x", "uav_y", "uav_z"]].iloc[-1].to_numpy(dtype=float)
    path = start + (end - start) * progress[:, None] * drift_scale
    ox, oy, oz = offset
    return pd.DataFrame(
        {
            "time": uav["time"],
            "platform_x": path[:, 0] + ox,
            "platform_y": path[:, 1] + oy,
            "platform_z": np.maximum(0.0, path[:, 2] + oz),
        }
    )


def _controlled_multirotor_demo(duration: float = 40.0, dt: float = 0.1) -> pd.DataFrame:
    time = np.arange(0.0, duration + dt * 0.5, dt)
    return pd.DataFrame(
        {
            "time": time,
            "uav_x": 1.8 * time + 16.0 * np.sin(time / 20.0 * 2.0 * np.pi),
            "uav_y": 14.0 * np.sin(time / 20.0 * 4.0 * np.pi + 0.5),
            "uav_z": 75.0 + 4.0 * np.sin(time / 26.0 * 2.0 * np.pi),
        }
    )


def _cut_segment(df: pd.DataFrame, duration: float, columns: list[str]) -> pd.DataFrame:
    segment = df[df["time"] <= duration].copy().reset_index(drop=True)
    segment["time"] = segment["time"] - float(segment["time"].iloc[0])
    for column in columns:
        segment[column] = segment[column] - float(segment[column].iloc[0])
    return segment


def _append_segment(parts: list[pd.DataFrame], segment: pd.DataFrame, columns: list[str], gap: float = 0.1) -> None:
    result = segment.copy()
    if parts:
        previous = parts[-1]
        previous_end_time = float(previous["time"].iloc[-1])
        result["time"] = result["time"] + previous_end_time + gap
        for column in columns:
            result[column] = result[column] + float(previous[column].iloc[-1])
    parts.append(result)


def _compose_switching_demo(
    multirotor: pd.DataFrame,
    fixed_wing: pd.DataFrame,
    high_speed: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    uav_parts: list[pd.DataFrame] = []
    platform_parts: list[pd.DataFrame] = []
    uav_columns = ["uav_x", "uav_y", "uav_z"]
    platform_columns = ["platform_x", "platform_y", "platform_z"]

    multirotor_demo = _controlled_multirotor_demo()
    segments = [
        (
            multirotor_demo,
            _linear_platform(multirotor_demo, (90.0, -42.0, -35.0), drift_scale=0.60),
        ),
        (
            _cut_segment(fixed_wing, 40.0, uav_columns),
            _linear_platform(_cut_segment(fixed_wing, 40.0, uav_columns), (360.0, 0.0, -80.0), drift_scale=0.92),
        ),
        (
            _cut_segment(high_speed, 40.0, uav_columns),
            _linear_platform(_cut_segment(high_speed, 40.0, uav_columns), (760.0, 100.0, -120.0), drift_scale=0.65),
        ),
    ]
    for uav_segment, platform_segment in segments:
        _append_segment(uav_parts, uav_segment, uav_columns)
        _append_segment(platform_parts, platform_segment, platform_columns)

    return pd.concat(uav_parts, ignore_index=True), pd.concat(platform_parts, ignore_index=True)


def _row(container: str, member: str) -> pd.Series:
    return pd.Series({"container": container, "member": member})


def _save(name: str, uav: pd.DataFrame, platform: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    uav.to_csv(OUTPUT_DIR / f"{name}_uav.csv", index=False)
    platform.to_csv(OUTPUT_DIR / f"{name}_platform.csv", index=False)


def _speed_stats(uav: pd.DataFrame) -> dict[str, float]:
    dt = uav["time"].diff()
    speed = np.sqrt(uav["uav_x"].diff() ** 2 + uav["uav_y"].diff() ** 2 + uav["uav_z"].diff() ** 2) / dt
    speed = speed.replace([np.inf, -np.inf], np.nan).dropna()
    return {
        "rows": int(len(uav)),
        "duration_s": float(uav["time"].max()),
        "mean_speed": float(speed.mean()),
        "p95_speed": float(speed.quantile(0.95)),
        "max_speed": float(speed.max()),
    }


def main() -> int:
    scenarios: list[dict[str, object]] = []

    multirotor_source = _load_member_trajectory(
        _row(
            "Real-Motor.zip",
            "waypoint/125_1/rfly_real_2023-05-23-15-53-54/_slash_mavros_slash_global_position_slash_local.csv",
        ),
        ARCHIVE_ROOTS,
    )
    multirotor = _normalize_trajectory(multirotor_source, dt=0.2, max_duration=120.0)
    _save("01_multirotor_real", multirotor, _linear_platform(multirotor, (70.0, -34.0, -24.0), drift_scale=0.55))
    scenarios.append({"scenario": "01_multirotor_real", "source": "Real-Motor.zip", **_speed_stats(multirotor)})

    time = np.arange(0.0, 120.0, 0.1)
    fixed_wing = pd.DataFrame(
        {
            "time": time,
            "uav_x": 16.0 * time,
            "uav_y": 80.0 * np.sin(time / 24.0),
            "uav_z": 80.0 + 8.0 * np.sin(time / 35.0),
        }
    )
    _save("02_fixed_wing_controlled", fixed_wing, _linear_platform(fixed_wing, (360.0, 0.0, -80.0), drift_scale=0.92))
    scenarios.append({"scenario": "02_fixed_wing_controlled", "source": "controlled fixed-wing trajectory", **_speed_stats(fixed_wing)})

    high_rng = np.random.default_rng(123)
    high_heading = np.cumsum(high_rng.normal(0.0, 0.36, len(time)))
    high_speed_values = np.clip(high_rng.normal(44.0, 22.0, len(time)), 0.0, 85.0)
    high_speed = pd.DataFrame(
        {
            "time": time,
            "uav_x": np.cumsum(high_speed_values * np.cos(high_heading) * 0.1),
            "uav_y": np.cumsum(high_speed_values * np.sin(high_heading) * 0.1),
            "uav_z": 120.0 + np.cumsum(high_rng.normal(0.0, 0.05, len(time))),
        }
    )
    _save("03_high_speed_controlled", high_speed, _linear_platform(high_speed, (760.0, 100.0, -120.0), drift_scale=0.65))
    scenarios.append({"scenario": "03_high_speed_controlled", "source": "controlled high-speed trajectory", **_speed_stats(high_speed)})

    switching_uav, switching_platform = _compose_switching_demo(multirotor, fixed_wing, high_speed)
    _save("04_switching_identification_demo", switching_uav, switching_platform)
    scenarios.append(
        {
            "scenario": "04_switching_identification_demo",
            "source": "stand test: multirotor -> fixed-wing -> high-speed",
            **_speed_stats(switching_uav),
        }
    )

    summary = pd.DataFrame(scenarios)
    summary.to_csv(OUTPUT_DIR / "app_scenarios_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
