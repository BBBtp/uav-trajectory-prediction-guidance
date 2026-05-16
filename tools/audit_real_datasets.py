from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.preprocessing import calculate_motion_angles, latlon_to_enu, normalize_time
from app.data.dataset_loader import read_table


TIME_CANDIDATES = ["time", "timestamp", "timestamp_sample", "time (us)", "rosbagTimestamp", "%time"]
X_CANDIDATES = ["uav_x", "x", "position_x", "local_position_x", "field.pose.pose.position.x"]
Y_CANDIDATES = ["uav_y", "y", "position_y", "local_position_y", "field.pose.pose.position.y"]
Z_CANDIDATES = ["uav_z", "z", "position_z", "altitude", "alt", "gps_altitude", "field.pose.pose.position.z"]
LAT_CANDIDATES = ["latitude", "lat", "gps_coord[0]"]
LON_CANDIDATES = ["longitude", "lon", "gps_coord[1]"]


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [str(column).lstrip("\ufeff").strip() for column in result.columns]
    return result


def _pick(columns: list[str], candidates: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _pick_prefixed(columns: list[str], prefixes: list[str]) -> str | None:
    lowered = {column.lower(): column for column in columns}
    for prefix in prefixes:
        for column_lower, column in lowered.items():
            if column_lower.startswith(prefix.lower()):
                return column
    return None


def _pick_time(columns: list[str], coordinate_column: str | None = None) -> str | None:
    if coordinate_column and "_f" in coordinate_column:
        suffix = coordinate_column.rsplit("_f", 1)[-1]
        time_col = _pick(columns, [f"timestamp_sample_f{suffix}", f"timestamp_f{suffix}"])
        if time_col:
            return time_col
    return _pick(columns, TIME_CANDIDATES) or _pick_prefixed(columns, ["timestamp_sample_f", "timestamp_f"])


def _normalize_seconds(values: pd.Series) -> pd.Series:
    seconds = pd.to_numeric(values, errors="coerce").astype("float64")
    diffs = seconds.dropna().sort_values().diff().dropna()
    positive = diffs[diffs > 0]
    if not positive.empty:
        median_dt = float(positive.median())
        if median_dt > 10_000_000.0:
            seconds = seconds / 1_000_000_000.0
        elif median_dt > 1000.0:
            seconds = seconds / 1_000_000.0
    return seconds


def _load_csv_sample_from_bytes(data: bytes, nrows: int) -> pd.DataFrame:
    try:
        return _clean_columns(pd.read_csv(io.BytesIO(data), sep=None, engine="python", nrows=nrows))
    except Exception:
        return _clean_columns(pd.read_csv(io.BytesIO(data), nrows=nrows))


def _trajectory_from_sample(df: pd.DataFrame) -> tuple[pd.DataFrame | None, dict[str, str]]:
    columns = list(df.columns)
    lat_col = _pick(columns, LAT_CANDIDATES) or _pick_prefixed(columns, ["lat_f"])
    lon_col = _pick(columns, LON_CANDIDATES) or _pick_prefixed(columns, ["lon_f"])
    time_col = _pick_time(columns, lat_col)
    x_col = _pick(columns, X_CANDIDATES)
    y_col = _pick(columns, Y_CANDIDATES)
    z_col = _pick(columns, Z_CANDIDATES) or _pick_prefixed(columns, ["alt_f"])
    if not time_col:
        return None, {}

    if x_col and y_col and z_col:
        trajectory = pd.DataFrame(
            {
                "time": _normalize_seconds(df[time_col]),
                "uav_x": df[x_col],
                "uav_y": df[y_col],
                "uav_z": df[z_col],
            }
        )
        mode = "xyz"
        cols = {"time_col": time_col, "x_col": x_col, "y_col": y_col, "z_col": z_col}
    elif lat_col and lon_col:
        trajectory = pd.DataFrame(
            {
                "time": _normalize_seconds(df[time_col]),
                "latitude": df[lat_col],
                "longitude": df[lon_col],
                "altitude": df[z_col] if z_col else 0.0,
            }
        )
        trajectory = latlon_to_enu(
            trajectory,
            "latitude",
            "longitude",
            "altitude",
            x_col="uav_x",
            y_col="uav_y",
            z_col="uav_z",
        )
        mode = "gps"
        cols = {"time_col": time_col, "lat_col": lat_col, "lon_col": lon_col, "z_col": z_col or ""}
    else:
        return None, {}

    trajectory = trajectory.dropna(subset=["time", "uav_x", "uav_y", "uav_z"])
    if len(trajectory) < 4:
        return None, {}
    trajectory = normalize_time(trajectory)
    trajectory = calculate_motion_angles(trajectory, "uav_x", "uav_y", "uav_z")
    cols["coord_mode"] = mode
    return trajectory, cols


def _trajectory_stats(trajectory: pd.DataFrame) -> dict[str, float]:
    time = trajectory["time"].to_numpy(dtype=float)
    position = trajectory[["uav_x", "uav_y", "uav_z"]].to_numpy(dtype=float)
    dt = np.diff(time)
    delta = np.diff(position, axis=0)
    valid = dt > 0
    if valid.sum() == 0:
        speed = np.array([0.0])
        avg_dt = 0.0
    else:
        speed = np.linalg.norm(delta[valid], axis=1) / dt[valid]
        avg_dt = float(np.mean(dt[valid]))
    duration = float(time[-1] - time[0]) if len(time) else 0.0
    return {
        "points": int(len(trajectory)),
        "duration_s": duration,
        "avg_dt_s": avg_dt,
        "x_span_m": float(np.nanmax(position[:, 0]) - np.nanmin(position[:, 0])),
        "y_span_m": float(np.nanmax(position[:, 1]) - np.nanmin(position[:, 1])),
        "z_span_m": float(np.nanmax(position[:, 2]) - np.nanmin(position[:, 2])),
        "mean_speed_m_s": float(np.nanmean(speed)),
        "p95_speed_m_s": float(np.nanpercentile(speed, 95)),
        "p99_speed_m_s": float(np.nanpercentile(speed, 99)),
        "max_speed_m_s": float(np.nanmax(speed)),
    }


def _suggest_type(mean_speed: float, robust_speed: float) -> str:
    if robust_speed >= 45.0 or mean_speed >= 25.0:
        return "high_speed"
    if robust_speed >= 18.0 or mean_speed >= 8.0:
        return "fixed_wing"
    return "multirotor"


def _candidate_score(name: str) -> int:
    lowered = name.lower()
    score = 0
    for token in ["gps", "grouped", "sync", "vehicle", "position", "local", "global", "trajectory", "flight"]:
        if token in lowered:
            score += 1
    if lowered.endswith(".csv"):
        score += 1
    return score


def _read_csv_head(path: Path, nrows: int) -> pd.DataFrame:
    try:
        return _clean_columns(pd.read_csv(path, sep=None, engine="python", nrows=nrows))
    except Exception:
        return _clean_columns(pd.read_csv(path, nrows=nrows))


def audit_csv(name: str, size_bytes: int, df: pd.DataFrame, container: str) -> dict[str, object]:
    trajectory, cols = _trajectory_from_sample(df)
    row: dict[str, object] = {
        "container": container,
        "member": name,
        "size_bytes": size_bytes,
        "sample_rows": int(len(df)),
        "columns": len(df.columns),
        "is_trajectory": bool(trajectory is not None),
        "coord_mode": cols.get("coord_mode", ""),
        "time_col": cols.get("time_col", ""),
        "x_col": cols.get("x_col", ""),
        "y_col": cols.get("y_col", ""),
        "z_col": cols.get("z_col", ""),
        "lat_col": cols.get("lat_col", ""),
        "lon_col": cols.get("lon_col", ""),
    }
    if trajectory is not None:
        stats = _trajectory_stats(trajectory)
        row.update(stats)
        row["suggested_type_by_speed"] = _suggest_type(stats["mean_speed_m_s"], stats["p95_speed_m_s"])
    else:
        row.update(
            {
                "points": 0,
                "duration_s": 0.0,
                "avg_dt_s": 0.0,
                "x_span_m": 0.0,
                "y_span_m": 0.0,
                "z_span_m": 0.0,
                "mean_speed_m_s": 0.0,
                "p95_speed_m_s": 0.0,
                "p99_speed_m_s": 0.0,
                "max_speed_m_s": 0.0,
                "suggested_type_by_speed": "",
            }
        )
    return row


def audit_zip(path: Path, sample_rows: int, max_members: int) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    with ZipFile(path) as zip_file:
        infos = [info for info in zip_file.infolist() if not info.is_dir()]
        csv_infos = [info for info in infos if info.filename.lower().endswith(".csv")]
        ulg_count = sum(1 for info in infos if info.filename.lower().endswith(".ulg"))
        nested_zip_count = sum(1 for info in infos if info.filename.lower().endswith(".zip"))
        candidates = sorted(csv_infos, key=lambda info: (_candidate_score(info.filename), info.file_size), reverse=True)
        for info in candidates[:max_members]:
            try:
                data = zip_file.read(info.filename)
                df = _load_csv_sample_from_bytes(data, sample_rows)
                rows.append(audit_csv(info.filename, info.file_size, df, path.name))
            except Exception as exc:
                rows.append(
                    {
                        "container": path.name,
                        "member": info.filename,
                        "size_bytes": info.file_size,
                        "sample_rows": 0,
                        "columns": 0,
                        "is_trajectory": False,
                        "error": str(exc),
                    }
                )
    summary = {
        "container": path.name,
        "size_bytes": path.stat().st_size,
        "files_total": len(infos),
        "csv_files": len(csv_infos),
        "ulg_files": ulg_count,
        "nested_zip_files": nested_zip_count,
        "sampled_csv_files": len(rows),
    }
    return rows, summary


def audit_root(root: Path, output_dir: Path, sample_rows: int, max_members: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for csv_path in sorted(root.glob("*.csv")):
        df = _read_csv_head(csv_path, sample_rows)
        rows.append(audit_csv(csv_path.name, csv_path.stat().st_size, df, "standalone"))
        summaries.append(
            {
                "container": csv_path.name,
                "size_bytes": csv_path.stat().st_size,
                "files_total": 1,
                "csv_files": 1,
                "ulg_files": 0,
                "nested_zip_files": 0,
                "sampled_csv_files": 1,
            }
        )

    for zip_path in sorted(root.glob("*.zip")):
        zip_rows, summary = audit_zip(zip_path, sample_rows, max_members)
        rows.extend(zip_rows)
        summaries.append(summary)

    details_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(summaries)
    details_path = output_dir / "real_dataset_audit_details.csv"
    summary_path = output_dir / "real_dataset_audit_summary.csv"
    report_path = output_dir / "real_dataset_audit_report.md"
    details_df.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    _write_report(report_path, summary_df, details_df)
    print(f"Summary saved: {summary_path}")
    print(f"Details saved: {details_path}")
    print(f"Report saved: {report_path}")


def _write_report(path: Path, summary_df: pd.DataFrame, details_df: pd.DataFrame) -> None:
    trajectory_df = details_df[details_df.get("is_trajectory", False) == True].copy()
    lines = ["# Real Dataset Audit", ""]
    lines.append("## Containers")
    lines.append("")
    for row in summary_df.to_dict("records"):
        lines.append(
            f"- `{row['container']}`: csv={row['csv_files']}, ulg={row['ulg_files']}, "
            f"nested_zip={row['nested_zip_files']}, sampled={row['sampled_csv_files']}"
        )
    lines.append("")
    lines.append("## Trajectory Candidates")
    lines.append("")
    if trajectory_df.empty:
        lines.append("No trajectory candidates were detected.")
    else:
        columns = [
            "container",
            "member",
            "coord_mode",
            "points",
            "duration_s",
            "mean_speed_m_s",
            "p95_speed_m_s",
            "max_speed_m_s",
            "suggested_type_by_speed",
        ]
        report_df = trajectory_df[columns].sort_values(["container", "max_speed_m_s"], ascending=[True, False])
        lines.extend(_markdown_table(report_df))
    lines.append("")
    lines.append("## Next Step")
    lines.append("")
    lines.append("Manually confirm labels for the three training classes: `multirotor`, `fixed_wing`, `high_speed`.")
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(df: pd.DataFrame) -> list[str]:
    headers = [str(column) for column in df.columns]
    result = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in df.to_dict("records"):
        values = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                value = f"{value:.3f}"
            values.append(str(value).replace("|", "/"))
        result.append("| " + " | ".join(values) + " |")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit large real UAV datasets and find trajectory candidates")
    parser.add_argument("--root", default=str(PROJECT_ROOT.parent), help="Directory with large ZIP/CSV datasets")
    parser.add_argument("--output-dir", default="datasets/analysis")
    parser.add_argument("--sample-rows", type=int, default=5000)
    parser.add_argument("--max-members", type=int, default=12, help="Max CSV members sampled per ZIP archive")
    args = parser.parse_args()
    audit_root(Path(args.root), Path(args.output_dir), args.sample_rows, args.max_members)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
