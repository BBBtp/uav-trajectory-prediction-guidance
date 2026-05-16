from __future__ import annotations

import pandas as pd
import matplotlib.dates  # noqa: F401
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from app.ui.labels import type_label


TYPE_COLORS = {
    "multirotor": "#1f77b4",
    "fixed_wing": "#2ca02c",
    "high_speed": "#d62728",
    "unknown": "#7f7f7f",
}


class SignalPlots(FigureCanvas):
    """Графики сигналов, идентификации и состояния сопровождения."""

    def __init__(self) -> None:
        self.figure = Figure(figsize=(12, 11), constrained_layout=True)
        super().__init__(self.figure)

    def plot(self, results: pd.DataFrame | None) -> None:
        self.figure.clear()
        if results is None or results.empty:
            axis = self.figure.add_subplot(111)
            axis.set_title("Нет результатов моделирования")
            self.draw()
            return
        axes = self.figure.subplots(7, 1, sharex=True)
        time = results["time"]
        low_confidence = results.get("type_confidence", pd.Series([1.0] * len(results))) < 0.5
        lost_tracking = ~results["is_tracking_available"].astype(bool)

        axes[0].plot(time, results["distance"], color="#1f77b4", linewidth=1.8)
        axes[0].fill_between(time, results["distance"].min(), results["distance"].max(), where=lost_tracking, color="#f4a261", alpha=0.22, label="нет сопровождения")
        axes[0].set_ylabel("Дистанция, м")
        axes[0].set_title("Дистанция до платформы")
        axes[0].legend(loc="upper right", fontsize=8)

        axes[1].plot(time, results["los_azimuth"], label="Азимут ЛВ", color="#6f42c1")
        axes[1].plot(time, results["command_azimuth"], label="Командный азимут", color="#d62728", alpha=0.85)
        axes[1].set_ylabel("Азимут, град")
        axes[1].legend(loc="upper right", ncol=2, fontsize=8)

        axes[2].plot(time, results["los_elevation"], label="Угол возвышения ЛВ", color="#ff7f0e")
        axes[2].plot(time, results["command_elevation"], label="Командный угол", color="#2ca02c", alpha=0.85)
        axes[2].set_ylabel("Угол, град")
        axes[2].legend(loc="upper right", ncol=2, fontsize=8)

        axes[3].plot(time, results["raw_u_azimuth"], label="Азимут до ограничения", color="#c1121f", alpha=0.35)
        axes[3].plot(time, results["u_azimuth"], label="Ограниченный азимут", color="#c1121f")
        axes[3].plot(time, results["raw_u_elevation"], label="Угол до ограничения", color="#0077b6", alpha=0.35)
        axes[3].plot(time, results["u_elevation"], label="Ограниченный угол", color="#0077b6")
        if "is_u_azimuth_saturated" in results.columns:
            saturated = results["is_u_azimuth_saturated"].astype(bool) | results["is_u_elevation_saturated"].astype(bool)
            axes[3].scatter(time[saturated], results.loc[saturated, "u_azimuth"], s=12, color="#111111", label="насыщение")
        axes[3].axhline(0, color="#555555", linewidth=0.8, alpha=0.5)
        axes[3].set_ylabel("Управление")
        axes[3].legend(loc="upper right", ncol=2, fontsize=8)

        axes[4].plot(time, results["type_confidence"], label="Оценка принадлежности", color="#17becf", linewidth=1.7)
        axes[4].plot(time, results["similarity_score"], label="Сходство", color="#8c564b", linewidth=1.2)
        axes[4].axhline(0.5, color="#d62728", linestyle="--", linewidth=1.0, label="порог 0.5")
        axes[4].fill_between(time, 0, 1, where=low_confidence, color="#e63946", alpha=0.14)
        axes[4].set_ylim(-0.05, 1.05)
        axes[4].set_ylabel("Идентификация")
        axes[4].legend(loc="upper right", ncol=3, fontsize=8)

        all_types = pd.concat([results["detected_uav_type"].astype(str), results["effective_uav_type"].astype(str)]).unique()
        codes = {code: idx for idx, code in enumerate(all_types)}
        detected = results["detected_uav_type"].astype(str).map(codes)
        effective = results["effective_uav_type"].astype(str).map(codes)
        axes[5].step(time, detected, where="post", color="#adb5bd", linewidth=1.2, label="определенный")
        axes[5].step(time, effective, where="post", color="#212529", linewidth=2.0, label="рабочий")
        changed = results["type_status"].astype(str) == "changed"
        uncertain = results["type_status"].astype(str) == "uncertain"
        axes[5].scatter(time[changed], effective[changed], s=28, marker="^", color="#2a9d8f", label="смена подтверждена")
        axes[5].scatter(time[uncertain], effective[uncertain], s=22, marker="x", color="#e63946", label="неуверенно")
        changes = results["effective_uav_type"].astype(str).ne(results["effective_uav_type"].astype(str).shift())
        for change_time in time[changes].iloc[1:]:
            for axis in axes:
                axis.axvline(change_time, color="#111111", linewidth=0.7, alpha=0.25)
        axes[5].set_yticks(list(codes.values()), [type_label(code) for code in codes.keys()])
        axes[5].set_ylabel("Тип БПЛА")
        axes[5].legend(loc="upper right", ncol=2, fontsize=8)

        reasons = results["tracking_loss_reason"].astype(str)
        reason_codes = {reason: idx for idx, reason in enumerate(reasons.unique())}
        axes[6].step(time, reasons.map(reason_codes), where="post", color="#6c757d")
        axes[6].set_yticks(list(reason_codes.values()), list(reason_codes.keys()))
        axes[6].set_ylabel("Причина потери")
        axes[6].set_xlabel("Время, с")

        for axis in axes:
            axis.grid(True, alpha=0.28)
            axis.label_outer()
            axis.tick_params(labelsize=8)
            axis.yaxis.label.set_size(9)
        axes[-1].tick_params(labelbottom=True)
        self.draw()
