from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from app.ui.labels import type_label


class ReplayPlot(FigureCanvas):
    """Пошаговое воспроизведение движения, прогноза и сближения."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(10, 7), constrained_layout=True)
        super().__init__(self.figure)

    @staticmethod
    def _parse_path(values: object) -> list[float]:
        if not isinstance(values, str) or not values.strip():
            return []
        return [float(value) for value in values.split(";") if value]

    def plot_frame(
        self,
        results: pd.DataFrame | None,
        index: int,
        show_full_path: bool = True,
        presentation_mode: bool = False,
    ) -> None:
        self.figure.clear()
        axis = self.figure.add_subplot(111)
        if results is None or results.empty:
            axis.set_title("Нет результатов моделирования")
            self.draw()
            return

        index = max(0, min(int(index), len(results) - 1))
        current = results.iloc[index]
        history = results.iloc[: index + 1]

        if show_full_path and not presentation_mode:
            axis.plot(results["uav_x"], results["uav_y"], color="#1f77b4", linewidth=1.1, alpha=0.22, label="полная траектория БПЛА")
            axis.plot(results["platform_x"], results["platform_y"], color="#2ca02c", linewidth=1.1, alpha=0.22, label="полная траектория платформы")
        history_tail = history.tail(220) if presentation_mode else history
        axis.plot(history_tail["uav_x"], history_tail["uav_y"], color="#1f77b4", linewidth=3.0 if presentation_mode else 2.4)
        axis.plot(history_tail["platform_x"], history_tail["platform_y"], color="#2ca02c", linewidth=2.8 if presentation_mode else 2.2)

        marker_size = 150 if presentation_mode else 90
        axis.scatter(current["uav_x"], current["uav_y"], s=marker_size, color="#1f77b4", edgecolor="white", linewidth=1.4, zorder=5, label="БПЛА")
        axis.scatter(current["platform_x"], current["platform_y"], s=marker_size, color="#2ca02c", edgecolor="white", linewidth=1.4, zorder=5, label="платформа")
        axis.scatter(current["predicted_x"], current["predicted_y"], s=180 if presentation_mode else 110, color="#d62728", marker="X", zorder=6, label="прогноз БПЛА")

        path_x = self._parse_path(current.get("predicted_path_x", ""))
        path_y = self._parse_path(current.get("predicted_path_y", ""))
        if path_x and len(path_x) == len(path_y):
            axis.plot(
                [current["uav_x"], *path_x],
                [current["uav_y"], *path_y],
                color="#d62728",
                linestyle=":",
                linewidth=2.6 if presentation_mode else 2.0,
                alpha=0.8,
                label="цепочка прогноза k+1...k+p",
            )

        axis.plot(
            [current["platform_x"], current["uav_x"]],
            [current["platform_y"], current["uav_y"]],
            color="#6c757d",
            linestyle="--",
            linewidth=1.8 if presentation_mode else 1.4,
            label="текущая линия визирования",
        )
        axis.plot(
            [current["platform_x"], current["predicted_x"]],
            [current["platform_y"], current["predicted_y"]],
            color="#d62728",
            linestyle="-",
            linewidth=2.4 if presentation_mode else 1.8,
            alpha=0.85,
            label="направление сближения",
        )

        info = (
            f"t = {current['time']:.1f} с\n"
            f"тип = {type_label(current['effective_uav_type'])}\n"
            f"принадлежность = {current['type_confidence']:.3f}\n"
            f"дистанция = {current['distance']:.1f} м\n"
            f"команда аз./угл. = {current['command_azimuth']:.1f} / {current['command_elevation']:.1f} град"
        )
        axis.text(
            0.012,
            0.988,
            info,
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=14 if presentation_mode else 10,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
        )

        axis.set_title("Демонстрация прогноза и сближения" if presentation_mode else "Пошаговое воспроизведение прогноза и сближения")
        axis.set_xlabel("X, м")
        axis.set_ylabel("Y, м")
        axis.axis("equal")
        axis.grid(True, alpha=0.3)
        axis.tick_params(labelsize=12 if presentation_mode else 10)
        axis.legend(loc="upper right", fontsize=11 if presentation_mode else 9, framealpha=0.9)
        self.draw()
