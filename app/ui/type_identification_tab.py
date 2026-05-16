from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.feature_extractor import extract_motion_features
from app.core.type_classifier_model import load_centroid_model, predict_centroid_model
from app.core.uav_type_identifier import detect_uav_type, load_reference_features
from app.ui.app_state import AppState
from app.ui.labels import FEATURE_LABELS, source_mode_label, status_label, type_label
from app.visualization.table_model import PandasTableModel


class TypeIdentificationTab(QWidget):
    def __init__(self, state: AppState, project_root: str | Path) -> None:
        super().__init__()
        self.state = state
        self.project_root = Path(project_root)
        self.reference_path = QLineEdit(str(self.project_root / "datasets" / "reference" / "reference_trajectory_features.csv"))
        self.model_path = QLineEdit(str(self.project_root / "models" / "uav_type_centroid_model_xlarge_balanced.json"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["centroid_model", "knn", "nearest", "centroid"])
        self.k_spin = QSpinBox()
        self.k_spin.setRange(1, 50)
        self.k_spin.setValue(5)
        self.threshold_spin = QDoubleSpinBox()
        self.threshold_spin.setRange(0.0, 1.0)
        self.threshold_spin.setSingleStep(0.05)
        self.threshold_spin.setValue(0.34)
        self.smoothing_spin = QDoubleSpinBox()
        self.smoothing_spin.setRange(0.0, 1.0)
        self.smoothing_spin.setSingleStep(0.05)
        self.smoothing_spin.setValue(1.0)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 1000)
        self.interval_spin.setValue(10)
        self.confirmation_spin = QSpinBox()
        self.confirmation_spin.setRange(1, 20)
        self.confirmation_spin.setValue(2)
        self.disable_stabilization = QCheckBox("Отключить стабилизацию типа")
        self.summary = QTextEdit()
        self.summary.setReadOnly(True)
        self.features_model = PandasTableModel()
        self.neighbors_model = PandasTableModel()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        choose_reference = QPushButton("Выбрать CSV эталонов")
        choose_model = QPushButton("Выбрать JSON модели")
        load_reference = QPushButton("Загрузить эталонные окна")
        evaluate = QPushButton("Оценить текущее окно")
        choose_reference.clicked.connect(self._choose_reference)
        choose_model.clicked.connect(self._choose_model)
        load_reference.clicked.connect(self.load_reference)
        evaluate.clicked.connect(self.evaluate_current_window)
        form.addRow("Файл признаков эталонов", self.reference_path)
        form.addRow(choose_reference, load_reference)
        form.addRow("Файл центроидной модели", self.model_path)
        form.addRow(choose_model)
        form.addRow("Метод идентификации", self.method_combo)
        form.addRow("k для kNN", self.k_spin)
        form.addRow("Порог уверенности", self.threshold_spin)
        form.addRow("Сглаживание измерений", self.smoothing_spin)
        form.addRow("Интервал идентификации, шагов", self.interval_spin)
        form.addRow("Подтверждений для смены типа", self.confirmation_spin)
        form.addRow(self.disable_stabilization)
        layout.addLayout(form)

        actions = QHBoxLayout()
        actions.addWidget(evaluate)
        layout.addLayout(actions)
        layout.addWidget(QLabel("Текущие признаки движения"))
        features_table = QTableView()
        features_table.setModel(self.features_model)
        layout.addWidget(features_table, 1)
        layout.addWidget(QLabel("Ближайшие эталоны / центроиды модели"))
        neighbors_table = QTableView()
        neighbors_table.setModel(self.neighbors_model)
        layout.addWidget(neighbors_table, 1)
        layout.addWidget(QLabel("Результат идентификации"))
        layout.addWidget(self.summary)

    def _choose_reference(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выберите reference_trajectory_features.csv", str(self.project_root / "datasets" / "reference"), "CSV (*.csv)")
        if path:
            self.reference_path.setText(path)

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Выберите JSON центроидной модели", str(self.project_root / "models"), "JSON (*.json)")
        if path:
            self.model_path.setText(path)

    def load_reference(self) -> None:
        try:
            self.state.reference_df = load_reference_features(self.reference_path.text().strip())
            self.summary.setText(f"Эталонная база загружена: {len(self.state.reference_df)} окон")
        except Exception as exc:
            self.summary.setText(f"Ошибка: {exc}\nСформируйте файл через tools/build_reference_features.py")

    def apply_settings(self) -> None:
        self.state.detection_method = self.method_combo.currentText()
        self.state.model_path = self.model_path.text().strip()
        self.state.detection_k = self.k_spin.value()
        self.state.confidence_threshold = self.threshold_spin.value()
        self.state.measurement_smoothing_alpha = self.smoothing_spin.value()
        self.state.type_detection_interval_steps = self.interval_spin.value()
        self.state.type_switch_confirmation_count = self.confirmation_spin.value()
        self.state.disable_type_stabilization = self.disable_stabilization.isChecked()

    def _detect_with_model(self, features: dict[str, float]) -> dict[str, object]:
        model = load_centroid_model(self.state.model_path)
        prediction = predict_centroid_model(model, features)
        neighbors = [
            {
                "reference_id": f"centroid_{label}",
                "source_dataset": "trained_model",
                "source_mode": "model",
                "flight_id": "centroid",
                "uav_type": label,
                "distance": prediction["distances"][label],
                "similarity_score": prediction["probabilities"][label],
            }
            for label in sorted(prediction["distances"], key=prediction["distances"].get)
        ]
        return {
            "detected_uav_type": prediction["detected_uav_type"],
            "type_confidence": prediction["type_confidence"],
            "nearest_reference_id": neighbors[0]["reference_id"],
            "nearest_reference_type": neighbors[0]["uav_type"],
            "reference_source_mode": "model",
            "similarity_score": neighbors[0]["similarity_score"],
            "method": self.state.detection_method,
            "neighbors": neighbors,
        }

    def evaluate_current_window(self) -> None:
        self.apply_settings()
        try:
            if self.state.unified_df is None:
                raise ValueError("Сначала сформируйте обработанный набор данных")
            if self.state.detection_method != "centroid_model" and self.state.reference_df is None:
                self.load_reference()
            window = self.state.unified_df.tail(30)[["time", "uav_x", "uav_y", "uav_z"]]
            features = extract_motion_features(window)
            if features is None:
                raise ValueError("Недостаточно точек в текущем окне")
            if self.state.detection_method == "centroid_model":
                result = self._detect_with_model(features)
            else:
                result = detect_uav_type(features, self.state.reference_df, self.state.detection_method, self.state.detection_k)
            self.state.detected_uav_type = str(result["detected_uav_type"])
            self.state.nearest_neighbors = list(result["neighbors"])
            features_df = pd.DataFrame(
                [{"Признак": FEATURE_LABELS.get(name, name), "Внутреннее имя": name, "Значение": value} for name, value in features.items()]
            )
            self.features_model.set_dataframe(features_df)
            self.neighbors_model.set_dataframe(pd.DataFrame(self.state.nearest_neighbors))
            warning = "\nПредупреждение: оценка принадлежности ниже порога" if float(result["type_confidence"]) < self.state.confidence_threshold else ""
            if result["reference_source_mode"] == "demo":
                warning += "\nПредупреждение: используется демонстрационная база эталонов"
            self.summary.setText(
                f"Определенный тип БПЛА: {type_label(result['detected_uav_type'])}\n"
                f"Оценка принадлежности к типу: {result['type_confidence']}\n"
                f"Ближайший эталон/центроид: {result['nearest_reference_id']}\n"
                f"Тип ближайшего эталона: {type_label(result['nearest_reference_type'])}\n"
                f"Источник: {source_mode_label(result['reference_source_mode'])}\n"
                f"Оценка сходства: {result['similarity_score']}\n"
                f"Метод: {result['method']}{warning}"
            )
        except Exception as exc:
            self.summary.setText(f"Ошибка идентификации: {exc}")

    def refresh_from_results(self) -> None:
        if self.state.results_df is None or self.state.results_df.empty:
            return
        last = self.state.results_df.iloc[-1]
        self.state.detected_uav_type = str(last["detected_uav_type"])
        warnings = []
        if str(last["reference_source_mode"]) == "demo":
            warnings.append("Предупреждение: используется демонстрационная база эталонов")
        if float(last["type_confidence"]) < self.state.confidence_threshold:
            warnings.append("Предупреждение: оценка принадлежности ниже порога")
        if str(last["type_status"]) == "insufficient_window":
            warnings.append("Предупреждение: окно идентификации еще не готово")
        self.summary.setText(
            f"Определенный тип БПЛА: {type_label(last['detected_uav_type'])}\n"
            f"Рабочий тип БПЛА: {type_label(last['effective_uav_type'])}\n"
            f"Кандидат на смену типа: {type_label(last['candidate_uav_type'])}\n"
            f"Число подтверждений кандидата: {last['candidate_count']}\n"
            f"Статус типа: {status_label(last['type_status'])}\n"
            f"Оценка принадлежности к типу: {last['type_confidence']}\n"
            f"Ближайший эталон/центроид: {last['nearest_reference_id']}\n"
            f"Тип ближайшего эталона: {type_label(last['nearest_reference_type'])}\n"
            f"Источник: {source_mode_label(last['reference_source_mode'])}\n"
            f"Оценка сходства: {last['similarity_score']}\n"
            + "\n".join(warnings)
        )
        top_ids = str(last.get("top_k_reference_ids", "")).split(";")
        top_types = str(last.get("top_k_reference_types", "")).split(";")
        top_distances = str(last.get("top_k_distances", "")).split(";")
        rows = [
            {"Эталон": rid, "Тип БПЛА": type_label(top_types[i]) if i < len(top_types) else "", "Расстояние": top_distances[i] if i < len(top_distances) else ""}
            for i, rid in enumerate(top_ids)
            if rid
        ]
        self.neighbors_model.set_dataframe(pd.DataFrame(rows))
