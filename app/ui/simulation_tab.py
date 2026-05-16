from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton, QTextEdit, QVBoxLayout, QWidget

from app.core.guidance_model import run_guidance_simulation
from app.core.metrics import calculate_metrics
from app.core.type_classifier_model import load_centroid_model
from app.core.uav_type_identifier import load_reference_features
from app.ui.app_state import AppState


class SimulationWorker(QThread):
    finished_ok = Signal(object, object)
    failed = Signal(str)

    def __init__(self, data, reference_df, uav_types_df, settings: dict[str, object], centroid_model=None) -> None:
        super().__init__()
        self.data = data
        self.reference_df = reference_df
        self.uav_types_df = uav_types_df
        self.settings = settings
        self.centroid_model = centroid_model

    def run(self) -> None:
        try:
            results = run_guidance_simulation(
                self.data,
                self.reference_df,
                self.uav_types_df,
                method=str(self.settings["method"]),
                k=int(self.settings["k"]),
                manual_uav_type=self.settings.get("manual_uav_type"),
                confidence_threshold=float(self.settings["confidence_threshold"]),
                type_detection_interval_steps=int(self.settings["type_detection_interval_steps"]),
                type_switch_confirmation_count=int(self.settings["type_switch_confirmation_count"]),
                disable_type_stabilization=bool(self.settings["disable_type_stabilization"]),
                measurement_smoothing_alpha=float(self.settings["measurement_smoothing_alpha"]),
                centroid_model=self.centroid_model,
            )
            self.finished_ok.emit(results, calculate_metrics(results))
        except Exception as exc:
            self.failed.emit(str(exc))


class SimulationTab(QWidget):
    simulation_done = Signal()

    def __init__(self, state: AppState, project_root: str | Path, parameters_provider, identification_settings_provider) -> None:
        super().__init__()
        self.state = state
        self.project_root = Path(project_root)
        self.parameters_provider = parameters_provider
        self.identification_settings_provider = identification_settings_provider
        self.worker: SimulationWorker | None = None
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status = QLabel("Ожидание запуска")
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        run_button = QPushButton("Запустить расчет")
        run_button.clicked.connect(self.run_simulation)
        layout.addWidget(run_button)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.log, 1)

    def _load_reference(self):
        if self.state.detection_method == "centroid_model":
            return pd.DataFrame()
        if self.state.reference_df is not None:
            return self.state.reference_df
        reference_path = self.project_root / "datasets" / "reference" / "reference_trajectory_features.csv"
        if not reference_path.exists():
            raise FileNotFoundError(
                "Не найден datasets/reference/reference_trajectory_features.csv. "
                "Сформируйте его через tools/build_reference_features.py или запустите демонстрационный режим."
            )
        self.state.reference_df = load_reference_features(str(reference_path))
        return self.state.reference_df

    def run_simulation(self) -> None:
        try:
            if self.state.unified_df is None:
                raise ValueError("Сначала сформируйте обработанный набор данных")
            self.identification_settings_provider()
            parameter_settings = self.parameters_provider()
            settings = {
                "method": self.state.detection_method,
                "k": self.state.detection_k,
                "confidence_threshold": self.state.confidence_threshold,
                "type_detection_interval_steps": self.state.type_detection_interval_steps,
                "type_switch_confirmation_count": self.state.type_switch_confirmation_count,
                "disable_type_stabilization": self.state.disable_type_stabilization,
                "measurement_smoothing_alpha": self.state.measurement_smoothing_alpha,
                "manual_uav_type": parameter_settings.get("manual_uav_type"),
            }
            reference_df = self._load_reference()
            centroid_model = (
                load_centroid_model(self.state.model_path)
                if self.state.detection_method == "centroid_model" and not settings["manual_uav_type"]
                else None
            )
            uav_types_df = pd.read_csv(self.project_root / "datasets" / "uav_types.csv")
            self.progress.setRange(0, 0)
            self.status.setText("Расчет выполняется")
            self.log.append(f"Строк для обработки: {len(self.state.unified_df)}")
            self.log.append(f"Метод идентификации: {settings['method']}")
            self.worker = SimulationWorker(self.state.unified_df.copy(), reference_df, uav_types_df, settings, centroid_model)
            self.worker.finished_ok.connect(self._done)
            self.worker.failed.connect(self._failed)
            self.worker.start()
        except Exception as exc:
            self.log.append(f"Ошибка запуска: {exc}")

    def _done(self, results, metrics) -> None:
        self.state.results_df = results
        self.state.metrics = metrics
        if not results.empty:
            self.state.detected_uav_type = str(results["detected_uav_type"].iloc[-1])
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.status.setText("Расчет завершен")
        self.log.append(f"Обработано точек: {len(results)}")
        self.log.append(f"Потерь сопровождения: {metrics['tracking_losses']}")
        self.log.append(f"Ограничений прогноза: {metrics['prediction_limited_count']}")
        if "type_status" in results.columns:
            uncertain = int((results["type_status"] == "uncertain").sum())
            demo_steps = int((results["reference_source_mode"] == "demo").sum())
            self.log.append(f"Неуверенных идентификаций: {uncertain}")
            self.log.append(f"Шагов с демонстрационными эталонами: {demo_steps}")
        if "is_u_azimuth_saturated" in results.columns:
            self.log.append(f"Насыщений управления по азимуту: {metrics.get('u_azimuth_saturation_count', 0)}")
        self.simulation_done.emit()

    def _failed(self, message: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status.setText("Ошибка расчета")
        self.log.append(message)
