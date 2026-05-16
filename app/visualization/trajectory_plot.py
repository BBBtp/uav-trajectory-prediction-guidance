from __future__ import annotations

import pandas as pd
import matplotlib.dates  # noqa: F401
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from app.ui.labels import type_label
from app.visualization.signal_plots import TYPE_COLORS


class TrajectoryPlot(FigureCanvas):
    """2D/3D-график траекторий БПЛА, платформы и прогноза."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(11, 8), constrained_layout=True)
        super().__init__(self.figure)

    def plot(self, unified: pd.DataFrame | None, results: pd.DataFrame | None, mode_3d: bool = True) -> None:
        self.figure.clear()
        if unified is None or unified.empty:
            axis = self.figure.add_subplot(111)
            axis.set_title("Нет данных для отображения")
            self.draw()
            return
        if mode_3d:
            axis = self.figure.add_subplot(111, projection="3d")
            axis.plot(unified["uav_x"], unified["uav_y"], unified["uav_z"], label="Измеренная траектория БПЛА", color="#1f77b4", linewidth=2.0)
            axis.plot(unified["platform_x"], unified["platform_y"], unified["platform_z"], label="Траектория платформы", color="#2ca02c", linewidth=2.0)
            if results is not None and not results.empty:
                type_column = "effective_uav_type" if "effective_uav_type" in results.columns else "detected_uav_type"
                for uav_type, group in results.groupby(type_column):
                    plot_group = group.iloc[:: max(len(group) // 180, 1)]
                    axis.scatter(
                        plot_group["predicted_x"],
                        plot_group["predicted_y"],
                        plot_group["predicted_z"],
                        s=10,
                        alpha=0.5,
                        label=f"Прогноз: {type_label(uav_type)}",
                        color=TYPE_COLORS.get(str(uav_type), "#d62728"),
                    )
                lost = results[~results["is_tracking_available"].astype(bool)]
                if not lost.empty:
                    axis.scatter(lost["uav_x"], lost["uav_y"], lost["uav_z"], s=20, marker="x", color="#f4a261", label="Нет сопровождения")
            axis.set_zlabel("Z, м")
            axis.view_init(elev=24, azim=-58)
        else:
            axis = self.figure.add_subplot(111)
            axis.plot(unified["uav_x"], unified["uav_y"], label="БПЛА", color="#1f77b4", linewidth=2.0)
            axis.plot(unified["platform_x"], unified["platform_y"], label="Платформа", color="#2ca02c", linewidth=2.0)
            if results is not None and not results.empty:
                plot_results = results.iloc[:: max(len(results) // 220, 1)]
                axis.scatter(plot_results["predicted_x"], plot_results["predicted_y"], s=10, label="Прогноз", color="#d62728", alpha=0.55)
        axis.set_title("Траектории и прогнозируемые положения")
        axis.set_xlabel("X, м")
        axis.set_ylabel("Y, м")
        axis.grid(True, alpha=0.3)
        axis.legend(loc="upper left", fontsize=9, framealpha=0.88)
        self.draw()
