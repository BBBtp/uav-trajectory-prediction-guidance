from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.data.dataset_adapters.drone_tracking_adapter import load_drone_tracking
from app.data.dataset_adapters.generic_csv_adapter import adapt_generic_csv, save_mapping
from app.data.dataset_adapters.pneuma_adapter import list_vehicle_ids, load_pneuma
from app.data.dataset_adapters.uav_sead_adapter import load_uav_sead
from app.data.dataset_loader import read_table
from app.data.validators import validation_message
from app.ui.app_state import AppState
from app.visualization.table_model import PandasTableModel


class MappingDialog(QDialog):
    def __init__(self, columns: list[str], targets: list[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Сопоставление колонок универсального CSV")
        self.combos: dict[str, QComboBox] = {}
        layout = QFormLayout(self)
        options = [""] + columns
        for target in targets:
            combo = QComboBox()
            combo.addItems(options)
            if target in columns:
                combo.setCurrentText(target)
            self.combos[target] = combo
            layout.addRow(target, combo)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def mapping(self) -> dict[str, str]:
        return {combo.currentText(): target for target, combo in self.combos.items() if combo.currentText()}


class DataTab(QWidget):
    def __init__(self, state: AppState, project_root: str | Path | None = None) -> None:
        super().__init__()
        self.state = state
        self.project_root = Path(project_root) if project_root is not None else Path.cwd()
        self.uav_path = QLineEdit()
        self.platform_path = QLineEdit()
        self.scenario_combo = QComboBox()
        self.scenarios = {
            "Мультиротор, реальная траектория": ("01_multirotor_real_uav.csv", "01_multirotor_real_platform.csv"),
            "БПЛА самолетного типа": ("02_fixed_wing_controlled_uav.csv", "02_fixed_wing_controlled_platform.csv"),
            "Скоростной БПЛА": ("03_high_speed_controlled_uav.csv", "03_high_speed_controlled_platform.csv"),
            "Составной тест идентификации": ("04_switching_identification_demo_uav.csv", "04_switching_identification_demo_platform.csv"),
        }
        self.vehicle_id = QComboBox()
        self.vehicle_id.setEditable(True)
        self.uav_source = QComboBox()
        self.uav_source.addItems(["UAV-SEAD", "Drone Tracking Dataset", "Универсальный CSV"])
        self.platform_source = QComboBox()
        self.platform_source.addItems(["Универсальный CSV", "pNEUMA"])
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.uav_model = PandasTableModel()
        self.platform_model = PandasTableModel()
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        scenario_row = QHBoxLayout()
        self.scenario_combo.addItems(list(self.scenarios.keys()))
        load_scenario = QPushButton("Загрузить демонстрационный сценарий")
        load_scenario.clicked.connect(self.load_selected_scenario)
        scenario_row.addWidget(QLabel("Готовый сценарий"))
        scenario_row.addWidget(self.scenario_combo, 1)
        scenario_row.addWidget(load_scenario)
        layout.addLayout(scenario_row)
        controls = QHBoxLayout()
        controls.addWidget(self._uav_box())
        controls.addWidget(self._platform_box())
        layout.addLayout(controls)
        splitter = QSplitter()
        uav_table = QTableView()
        uav_table.setModel(self.uav_model)
        platform_table = QTableView()
        platform_table.setModel(self.platform_model)
        splitter.addWidget(uav_table)
        splitter.addWidget(platform_table)
        layout.addWidget(splitter, 1)
        layout.addWidget(QLabel("Журнал загрузки и валидации"))
        layout.addWidget(self.log)

    def _uav_box(self) -> QGroupBox:
        box = QGroupBox("Траектория БПЛА")
        form = QFormLayout(box)
        choose = QPushButton("Выбрать файл/папку")
        load = QPushButton("Загрузить БПЛА")
        choose.clicked.connect(lambda: self._choose_path(self.uav_path, allow_directory=True))
        load.clicked.connect(self._load_uav)
        form.addRow("Источник", self.uav_source)
        form.addRow("Путь", self.uav_path)
        form.addRow(choose, load)
        return box

    def _platform_box(self) -> QGroupBox:
        box = QGroupBox("Движущаяся платформа")
        form = QFormLayout(box)
        choose = QPushButton("Выбрать файл")
        ids = QPushButton("Найти vehicle_id")
        load = QPushButton("Загрузить платформу")
        choose.clicked.connect(lambda: self._choose_path(self.platform_path, allow_directory=False))
        ids.clicked.connect(self._load_vehicle_ids)
        load.clicked.connect(self._load_platform)
        form.addRow("Источник", self.platform_source)
        form.addRow("Путь", self.platform_path)
        form.addRow("vehicle_id", self.vehicle_id)
        form.addRow(choose, ids)
        form.addRow(load)
        return box

    def _choose_path(self, target: QLineEdit, allow_directory: bool) -> None:
        if allow_directory:
            path = QFileDialog.getExistingDirectory(self, "Выберите папку")
            if not path:
                path, _ = QFileDialog.getOpenFileName(self, "Выберите файл")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Выберите файл")
        if path:
            target.setText(path)

    def _load_uav(self) -> None:
        try:
            source = self.uav_source.currentText()
            path = self.uav_path.text().strip()
            if source == "UAV-SEAD":
                df = load_uav_sead(path)
            elif source == "Drone Tracking Dataset":
                df = load_drone_tracking(path)
            else:
                mapping = self._ask_mapping(path, ["time", "uav_x", "uav_y", "uav_z", "current_azimuth", "current_elevation"])
                df = adapt_generic_csv(path, mapping, "uav")
            self.state.uav_df = df
            self.uav_model.set_dataframe(df.head(500))
            self.log.append(validation_message(df, ["time", "uav_x", "uav_y", "uav_z"]))
        except Exception as exc:
            self.log.append(f"Ошибка загрузки БПЛА: {exc}")

    def _load_ready_uav(self, path: Path) -> None:
        df = adapt_generic_csv(str(path), {"time": "time", "uav_x": "uav_x", "uav_y": "uav_y", "uav_z": "uav_z"}, "uav")
        self.state.uav_df = df
        self.uav_model.set_dataframe(df.head(500))
        self.uav_path.setText(str(path))
        self.uav_source.setCurrentText("Универсальный CSV")
        self.log.append(validation_message(df, ["time", "uav_x", "uav_y", "uav_z"]))

    def _load_vehicle_ids(self) -> None:
        try:
            ids = list_vehicle_ids(self.platform_path.text().strip())
            self.vehicle_id.clear()
            self.vehicle_id.addItems(ids)
            self.log.append(f"Найдено vehicle_id: {len(ids)}")
        except Exception as exc:
            self.log.append(f"Ошибка поиска vehicle_id: {exc}")

    def _load_platform(self) -> None:
        try:
            source = self.platform_source.currentText()
            path = self.platform_path.text().strip()
            if source == "pNEUMA":
                vehicle = self.vehicle_id.currentText().strip() or None
                df = load_pneuma(path, vehicle)
            else:
                mapping = self._ask_mapping(path, ["time", "platform_x", "platform_y", "platform_z"])
                df = adapt_generic_csv(path, mapping, "platform")
            self.state.platform_df = df
            self.platform_model.set_dataframe(df.head(500))
            self.log.append(validation_message(df, ["time", "platform_x", "platform_y", "platform_z"]))
        except Exception as exc:
            self.log.append(f"Ошибка загрузки платформы: {exc}")

    def _load_ready_platform(self, path: Path) -> None:
        df = adapt_generic_csv(
            str(path),
            {"time": "time", "platform_x": "platform_x", "platform_y": "platform_y", "platform_z": "platform_z"},
            "platform",
        )
        self.state.platform_df = df
        self.platform_model.set_dataframe(df.head(500))
        self.platform_path.setText(str(path))
        self.platform_source.setCurrentText("Универсальный CSV")
        self.log.append(validation_message(df, ["time", "platform_x", "platform_y", "platform_z"]))

    def load_selected_scenario(self) -> None:
        try:
            uav_name, platform_name = self.scenarios[self.scenario_combo.currentText()]
            scenario_dir = self.project_root / "datasets" / "processed" / "app_scenarios"
            self._load_ready_uav(scenario_dir / uav_name)
            self._load_ready_platform(scenario_dir / platform_name)
            self.log.append(f"Загружен сценарий: {self.scenario_combo.currentText()}")
        except Exception as exc:
            self.log.append(f"Ошибка загрузки сценария: {exc}")

    def _ask_mapping(self, path: str, targets: list[str]) -> dict[str, str]:
        raw = read_table(path)
        dialog = MappingDialog(list(raw.columns), targets, self)
        if dialog.exec() != QDialog.Accepted:
            raise ValueError("Сопоставление колонок отменено")
        mapping = dialog.mapping()
        required = targets[:4] if "uav_x" in targets else targets[:3]
        missing = [target for target in required if target not in mapping.values()]
        if missing:
            raise ValueError("Не сопоставлены обязательные поля: " + ", ".join(missing))
        save_mapping(mapping, str(Path(path).with_suffix(Path(path).suffix + ".mapping.json")))
        return mapping
