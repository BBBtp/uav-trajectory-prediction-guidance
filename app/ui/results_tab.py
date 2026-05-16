from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QTabWidget, QTableView, QTextEdit, QVBoxLayout, QWidget

from app.core.export import export_results
from app.ui.app_state import AppState
from app.ui.labels import type_label
from app.visualization.presentation_plots import PresentationPlots
from app.visualization.signal_plots import SignalPlots
from app.visualization.table_model import PandasTableModel
from app.visualization.trajectory_plot import TrajectoryPlot


class ResultsTab(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.trajectory_plot = TrajectoryPlot()
        self.presentation_plots = PresentationPlots()
        self.signal_plots = SignalPlots()
        self.table_model = PandasTableModel()
        self.metrics_box = QTextEdit()
        self.metrics_box.setReadOnly(True)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        refresh = QPushButton("Обновить графики")
        export = QPushButton("Экспорт CSV/Excel")
        export_figures = QPushButton("Экспорт графиков PNG")
        refresh.clicked.connect(self.refresh)
        export.clicked.connect(self.export)
        export_figures.clicked.connect(self.export_figures)
        controls.addWidget(refresh)
        controls.addWidget(export)
        controls.addWidget(export_figures)
        layout.addLayout(controls)

        self.metrics_box.setMaximumHeight(185)
        layout.addWidget(self.metrics_box)

        result_tabs = QTabWidget()
        result_tabs.addTab(self.trajectory_plot, "Траектория и прогноз")
        result_tabs.addTab(self.presentation_plots, "Для презентации")
        result_tabs.addTab(self.signal_plots, "Сигналы и диагностика")
        table = QTableView()
        table.setModel(self.table_model)
        result_tabs.addTab(table, "Таблица результатов")
        layout.addWidget(result_tabs, 1)

    def refresh(self) -> None:
        self.trajectory_plot.plot(self.state.unified_df, self.state.results_df, mode_3d=True)
        self.presentation_plots.plot(self.state.results_df, confidence_threshold=self.state.confidence_threshold)
        self.signal_plots.plot(self.state.results_df)
        if self.state.results_df is not None:
            self.table_model.set_dataframe(self.state.results_df.head(1000))
        self.metrics_box.setText(self._summary_text())

    def export(self) -> None:
        if self.state.results_df is None:
            self.metrics_box.setText("Нет результатов для экспорта")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт результатов", "results/exports/result.csv", "CSV (*.csv);;Excel (*.xlsx)")
        if path:
            saved = export_results(self.state.results_df, Path(path))
            self.metrics_box.append(f"Экспортировано: {saved}")

    def export_figures(self) -> None:
        if self.state.results_df is None:
            self.metrics_box.setText("Нет результатов для экспорта графиков")
            return
        folder = QFileDialog.getExistingDirectory(self, "Выберите папку для графиков", "results/exports")
        if not folder:
            return
        output = Path(folder)
        output.mkdir(parents=True, exist_ok=True)
        self.trajectory_plot.figure.savefig(output / "trajectory_and_prediction.png", dpi=180)
        self.presentation_plots.figure.savefig(output / "presentation_summary.png", dpi=180)
        self.signal_plots.figure.savefig(output / "signals_and_diagnostics.png", dpi=180)
        self.metrics_box.append(f"Графики экспортированы в: {output}")

    def _summary_text(self) -> str:
        results = self.state.results_df
        if results is None or results.empty:
            return "Нет результатов моделирования"
        ready = results[results["detected_uav_type"].astype(str) != "unknown"]
        detected = ready["detected_uav_type"].astype(str).value_counts()
        effective = results["effective_uav_type"].astype(str).value_counts()
        detected_text = "нет данных" if detected.empty else f"{type_label(detected.index[0])} ({detected.iloc[0] / max(len(ready), 1) * 100:.1f}%)"
        effective_text = "нет данных" if effective.empty else f"{type_label(effective.index[0])} ({effective.iloc[0] / len(results) * 100:.1f}%)"
        m = self.state.metrics
        return "\n".join(
            [
                f"Определенный тип: {detected_text}",
                f"Рабочий тип параметров: {effective_text}",
                f"Средняя оценка принадлежности: {float(results['type_confidence'].mean()):.3f}",
                f"Сопровождение: {m.get('tracking_time_percent', 0):.2f}%",
                f"Потерь сопровождения: {m.get('tracking_losses', 0)}",
                f"Ограничений прогноза: {m.get('prediction_limited_count', 0)}",
                f"Превышений скорости: {m.get('speed_limit_violations', 0)}",
                f"Превышений ускорения: {m.get('acceleration_limit_violations', 0)}",
                "",
                "Ограничения прогноза не являются ошибкой: они показывают срабатывание проверки физически допустимого коридора движения.",
                "Этапы алгоритма: измерение -> сглаживание -> идентификация типа -> прогноз -> коррекция -> команды.",
            ]
        )
