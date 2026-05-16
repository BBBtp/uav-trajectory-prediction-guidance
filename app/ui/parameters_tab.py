from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QLabel, QPushButton, QSpinBox, QTextEdit, QVBoxLayout, QWidget

from app.core.constraints import UavParameters, get_uav_parameters, load_uav_types
from app.ui.app_state import AppState
from app.ui.labels import PARAMETER_LABELS, status_label, type_label


class ParametersTab(QWidget):
    def __init__(self, state: AppState, uav_types_path: str | Path) -> None:
        super().__init__()
        self.state = state
        self.uav_types_path = Path(uav_types_path)
        self.type_combo = QComboBox()
        self.override_checkbox = QCheckBox("Ручной выбор типа БПЛА")
        self.detected_label = QLabel("Автоматически выбранный тип: неизвестно")
        self.effective_label = QLabel("Эффективный тип параметров: неизвестно")
        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.widgets: dict[str, QSpinBox | QDoubleSpinBox] = {}
        self._build_ui()
        self._load_types()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.type_combo.currentIndexChanged.connect(self._apply_type)
        self.override_checkbox.stateChanged.connect(self._remember_type)
        form.addRow(self.detected_label)
        form.addRow(self.effective_label)
        form.addRow(QLabel("Параметры стабилизации типа задаются во вкладке \"Идентификация типа БПЛА\"."))
        form.addRow(self.override_checkbox)
        form.addRow("Тип для ручного выбора", self.type_combo)
        for name in [
            "regression_window",
            "prediction_horizon",
            "dt",
            "max_speed",
            "max_acceleration",
            "max_yaw_rate",
            "max_pitch_rate",
            "k_azimuth",
            "k_elevation",
            "n_azimuth",
            "n_elevation",
            "tracking_sector_azimuth",
            "tracking_sector_elevation",
        ]:
            widget: QSpinBox | QDoubleSpinBox
            if name in {"regression_window", "prediction_horizon"}:
                widget = QSpinBox()
                widget.setRange(1, 1000)
            else:
                widget = QDoubleSpinBox()
                widget.setRange(0.0, 10000.0)
                widget.setDecimals(3)
            self.widgets[name] = widget
            form.addRow(PARAMETER_LABELS.get(name, name), widget)
        apply_button = QPushButton("Применить настройки")
        apply_button.clicked.connect(self._remember_type)
        layout.addLayout(form)
        layout.addWidget(apply_button)
        layout.addWidget(QLabel("Описание выбранного типа"))
        layout.addWidget(self.info)

    def _load_types(self) -> None:
        df = load_uav_types(self.uav_types_path)
        self.type_combo.clear()
        for _, row in df.iterrows():
            self.type_combo.addItem(f"{type_label(row['type_code'])} - {row['type_name']}", str(row["type_code"]))
        self._apply_type()

    def _apply_type(self) -> None:
        if self.type_combo.count() == 0:
            return
        type_code = self.type_combo.currentData()
        params = get_uav_parameters(self.uav_types_path, type_code)
        self.state.uav_type_id = int(params.type_id)
        self.state.manual_uav_type = params.type_code
        for field_name, widget in self.widgets.items():
            widget.setValue(getattr(params, field_name))
        self.info.setText(
            f"Код типа: {type_label(params.type_code)}\n"
            f"Название: {params.type_name}\n"
            f"Характер движения: {params.movement_character}"
        )

    def _remember_type(self) -> None:
        self.state.manual_override_enabled = self.override_checkbox.isChecked()
        self.state.manual_uav_type = str(self.type_combo.currentData())

    def current_parameters(self) -> UavParameters:
        type_code = str(self.type_combo.currentData())
        base = get_uav_parameters(self.uav_types_path, type_code)
        values = {name: widget.value() for name, widget in self.widgets.items()}
        return UavParameters(
            type_id=base.type_id,
            type_code=base.type_code,
            type_name=base.type_name,
            movement_character=base.movement_character,
            regression_window=int(values["regression_window"]),
            prediction_horizon=int(values["prediction_horizon"]),
            dt=float(values["dt"]),
            max_speed=float(values["max_speed"]),
            max_acceleration=float(values["max_acceleration"]),
            max_yaw_rate=float(values["max_yaw_rate"]),
            max_pitch_rate=float(values["max_pitch_rate"]),
            k_azimuth=float(values["k_azimuth"]),
            k_elevation=float(values["k_elevation"]),
            n_azimuth=float(values["n_azimuth"]),
            n_elevation=float(values["n_elevation"]),
            tracking_sector_azimuth=float(values["tracking_sector_azimuth"]),
            tracking_sector_elevation=float(values["tracking_sector_elevation"]),
        )

    def current_settings(self) -> dict[str, object]:
        self._remember_type()
        return {
            "manual_uav_type": self.state.manual_uav_type if self.state.manual_override_enabled else None,
            "manual_override_enabled": self.state.manual_override_enabled,
        }

    def update_detected_type(self) -> None:
        self.detected_label.setText(f"Автоматически выбранный тип: {type_label(self.state.detected_uav_type)}")
        if self.state.results_df is not None and not self.state.results_df.empty:
            last = self.state.results_df.iloc[-1]
            self.effective_label.setText(f"Эффективный тип параметров: {type_label(last['effective_uav_type'])} ({status_label(last['type_status'])})")
