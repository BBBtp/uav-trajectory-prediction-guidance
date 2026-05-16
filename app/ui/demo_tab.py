from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.guidance_model import run_guidance_simulation
from app.core.metrics import calculate_metrics
from app.core.preprocessing import merge_real_trajectories
from app.core.type_classifier_model import load_centroid_model
from app.ui.labels import type_label
from app.visualization.table_model import PandasTableModel


class DemoBatchWorker(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, project_root: Path, scenarios: dict[str, tuple[str, str]], include_switching: bool) -> None:
        super().__init__()
        self.project_root = project_root
        self.scenarios = scenarios
        self.include_switching = include_switching

    def run(self) -> None:
        try:
            scenario_dir = self.project_root / "datasets" / "processed" / "app_scenarios"
            uav_types_df = pd.read_csv(self.project_root / "datasets" / "uav_types.csv")
            centroid_model = load_centroid_model(self.project_root / "models" / "uav_type_centroid_model_xlarge_balanced.json")
            rows: list[dict[str, object]] = []
            for scenario_name, (uav_name, platform_name) in self.scenarios.items():
                if "Составной" in scenario_name and not self.include_switching:
                    continue
                uav_df = pd.read_csv(scenario_dir / uav_name)
                platform_df = pd.read_csv(scenario_dir / platform_name)
                unified = merge_real_trajectories(uav_df, platform_df, dt=0.1, uav_type="auto")
                results = run_guidance_simulation(
                    unified,
                    pd.DataFrame(),
                    uav_types_df,
                    method="centroid_model",
                    centroid_model=centroid_model,
                    confidence_threshold=0.34,
                    type_switch_confirmation_count=2,
                )
                metrics = calculate_metrics(results)
                ready = results[results["detected_uav_type"].astype(str) != "unknown"]
                detected = ready["detected_uav_type"].astype(str).value_counts()
                effective = results["effective_uav_type"].astype(str).value_counts()
                detected_type = detected.index[0] if not detected.empty else "unknown"
                effective_type = effective.index[0] if not effective.empty else "unknown"
                rows.append(
                    {
                        "Сценарий": scenario_name,
                        "Определенный тип": type_label(detected_type),
                        "Рабочий тип": type_label(effective_type),
                        "Сопровождение, %": round(float(metrics["tracking_time_percent"]), 2),
                        "Потери": int(metrics["tracking_losses"]),
                        "Средняя оценка принадлежности": round(float(metrics["mean_type_confidence"]), 3),
                        "Ограничения прогноза": int(metrics["prediction_limited_count"]),
                        "Превышения ускорения": int(metrics["acceleration_limit_violations"]),
                    }
                )
            self.finished_ok.emit(pd.DataFrame(rows))
        except Exception as exc:
            self.failed.emit(str(exc))


class DemoTab(QWidget):
    demo_requested = Signal(str)

    def __init__(self, project_root: str | Path, scenarios: dict[str, tuple[str, str]]) -> None:
        super().__init__()
        self.project_root = Path(project_root)
        self.scenarios = scenarios
        self.worker: DemoBatchWorker | None = None
        self.scenario_combo = QComboBox()
        self.scenario_combo.addItems(list(scenarios.keys()))
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.summary_model = PandasTableModel()
        self.summary_df = pd.DataFrame()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        run_selected = QPushButton("Демо-прогон выбранного сценария")
        run_main = QPushButton("Сводный прогон 3 сценариев")
        run_all = QPushButton("Прогнать с составным тестом")
        export = QPushButton("Экспорт отчета")
        run_selected.clicked.connect(lambda: self.demo_requested.emit(self.scenario_combo.currentText()))
        run_main.clicked.connect(lambda: self.run_batch(include_switching=False))
        run_all.clicked.connect(lambda: self.run_batch(include_switching=True))
        export.clicked.connect(self.export_summary)
        top.addWidget(QLabel("Сценарий"))
        top.addWidget(self.scenario_combo, 1)
        top.addWidget(run_selected)
        top.addWidget(run_main)
        top.addWidget(run_all)
        top.addWidget(export)
        layout.addLayout(top)
        layout.addWidget(self.progress)

        note = QTextEdit()
        note.setReadOnly(True)
        note.setMaximumHeight(92)
        note.setText(
            "Основные сценарии используются как корректные отдельные полеты: один сценарий — один тип БПЛА. "
            "Составной тест нужен только для демонстрации адаптивности блока идентификации и смены параметров модели, "
            "а не как физическая модель одного реального аппарата."
        )
        layout.addWidget(note)

        table = QTableView()
        table.setModel(self.summary_model)
        layout.addWidget(table, 1)
        layout.addWidget(self.log)

    def run_batch(self, include_switching: bool) -> None:
        self.progress.setRange(0, 0)
        self.log.append("Запущен сводный прогон сценариев")
        self.worker = DemoBatchWorker(self.project_root, self.scenarios, include_switching)
        self.worker.finished_ok.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.worker.start()

    def _done(self, summary_df: pd.DataFrame) -> None:
        self.summary_df = summary_df
        self.summary_model.set_dataframe(summary_df)
        output = self.project_root / "results" / "exports"
        output.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(output / "demo_scenarios_summary.csv", index=False, encoding="utf-8-sig")
        summary_df.to_excel(output / "demo_scenarios_summary.xlsx", index=False)
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.log.append(f"Сводный прогон завершен: {len(summary_df)} сценариев")
        self.log.append(f"Отчет сохранен: {output / 'demo_scenarios_summary.xlsx'}")

    def _failed(self, message: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.log.append(f"Ошибка сводного прогона: {message}")

    def export_summary(self) -> None:
        if self.summary_df.empty:
            self.log.append("Нет сводной таблицы для экспорта")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт отчета", "results/exports/demo_scenarios_summary.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".xlsx":
            self.summary_df.to_excel(output, index=False)
        else:
            self.summary_df.to_csv(output, index=False, encoding="utf-8-sig")
        self.log.append(f"Отчет экспортирован: {output}")
