from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from app.ui.labels import type_label


class PresentationPlots(FigureCanvas):
    """Компактные графики результатов для демонстрации и защиты."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(12, 8), constrained_layout=True)
        super().__init__(self.figure)

    def plot(self, results: pd.DataFrame | None, confidence_threshold: float = 0.34) -> None:
        self.figure.clear()
        if results is None or results.empty:
            axis = self.figure.add_subplot(111)
            axis.set_title("Нет результатов моделирования")
            self.draw()
            return

        axes = self.figure.subplots(4, 1, sharex=True, height_ratios=[1.2, 1.0, 1.0, 0.8])
        time = results["time"]

        axes[0].plot(time, results["distance"], color="#1f77b4", linewidth=2.2)
        axes[0].set_title("Дистанция до платформы")
        axes[0].set_ylabel("м")

        confidence = results["type_confidence"]
        axes[1].plot(time, confidence, color="#17becf", linewidth=2.0, label="оценка принадлежности")
        axes[1].axhline(confidence_threshold, color="#d62728", linestyle="--", linewidth=1.4, label=f"порог {confidence_threshold:.2f}")
        axes[1].fill_between(time, 0, 1, where=confidence < confidence_threshold, color="#e63946", alpha=0.12)
        axes[1].set_ylim(-0.03, 1.03)
        axes[1].set_title("Оценка принадлежности к типу")
        axes[1].set_ylabel("принадлежность")
        axes[1].legend(loc="upper right", fontsize=9)

        type_series = results["effective_uav_type"].astype(str)
        detected_series = results["detected_uav_type"].astype(str)
        labels = list(dict.fromkeys(pd.concat([type_series, detected_series]).tolist()))
        codes = {label: index for index, label in enumerate(labels)}
        axes[2].step(time, detected_series.map(codes), where="post", color="#adb5bd", linewidth=1.2, label="определенный")
        axes[2].step(time, type_series.map(codes), where="post", color="#212529", linewidth=2.4, label="рабочий")
        changed = results["type_status"].astype(str) == "changed"
        if changed.any():
            axes[2].scatter(time[changed], type_series.map(codes)[changed], marker="^", s=45, color="#2a9d8f", label="смена типа")
        axes[2].set_yticks(list(codes.values()), [type_label(code) for code in codes.keys()])
        axes[2].set_title("Определенный тип БПЛА")
        axes[2].set_ylabel("тип")
        axes[2].legend(loc="upper right", ncol=3, fontsize=9)

        tracking = results["is_tracking_available"].astype(bool)
        axes[3].fill_between(time, 0, 1, where=tracking, color="#2ca02c", alpha=0.32, label="сопровождение есть")
        axes[3].fill_between(time, 0, 1, where=~tracking, color="#d62728", alpha=0.32, label="потеря сопровождения")
        axes[3].set_ylim(0, 1)
        axes[3].set_yticks([0, 1], ["нет", "есть"])
        axes[3].set_title("Статус сопровождения")
        axes[3].set_xlabel("Время, с")
        axes[3].legend(loc="upper right", ncol=2, fontsize=9)

        for axis in axes:
            axis.grid(True, alpha=0.3)
            axis.tick_params(labelsize=9)
            axis.title.set_size(12)
            axis.yaxis.label.set_size(10)
        self.draw()
