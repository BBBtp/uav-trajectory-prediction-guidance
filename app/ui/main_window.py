from __future__ import annotations

from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import QMainWindow, QTabWidget

from app.data.demo_data import build_demo_dataset
from app.ui.app_state import AppState
from app.ui.data_tab import DataTab
from app.ui.demo_tab import DemoTab
from app.ui.parameters_tab import ParametersTab
from app.ui.preprocessing_tab import PreprocessingTab
from app.ui.replay_tab import ReplayTab
from app.ui.results_tab import ResultsTab
from app.ui.simulation_tab import SimulationTab
from app.ui.type_identification_tab import TypeIdentificationTab


class MainWindow(QMainWindow):
    def __init__(self, project_root: str | Path, demo_mode: bool = False) -> None:
        super().__init__()
        self.project_root = Path(project_root)
        self.state = AppState()
        self.setWindowTitle("Макет прогнозирования траектории и наведения БПЛА")
        self.resize(1450, 900)
        self.tabs = QTabWidget()
        self.open_replay_after_simulation = False
        self.parameters_tab = ParametersTab(self.state, self.project_root / "datasets" / "uav_types.csv")
        self.data_tab = DataTab(self.state, self.project_root)
        self.demo_tab = DemoTab(self.project_root, self.data_tab.scenarios)
        self.preprocessing_tab = PreprocessingTab(self.state)
        self.type_identification_tab = TypeIdentificationTab(self.state, self.project_root)
        self.simulation_tab = SimulationTab(self.state, self.project_root, self.parameters_tab.current_settings, self.type_identification_tab.apply_settings)
        self.results_tab = ResultsTab(self.state)
        self.replay_tab = ReplayTab(self.state)
        self.demo_tab.demo_requested.connect(self.run_demo_scenario)
        self.simulation_tab.simulation_done.connect(self._refresh_outputs)
        self.tabs.addTab(self.demo_tab, "Демо-защита")
        self.tabs.addTab(self.data_tab, "Исходные данные")
        self.tabs.addTab(self.preprocessing_tab, "Предобработка")
        self.tabs.addTab(self.type_identification_tab, "Идентификация типа БПЛА")
        self.tabs.addTab(self.parameters_tab, "Параметры модели")
        self.tabs.addTab(self.simulation_tab, "Моделирование")
        self.tabs.addTab(self.replay_tab, "Воспроизведение")
        self.tabs.addTab(self.results_tab, "Результаты")
        self.setCentralWidget(self.tabs)
        if demo_mode:
            self.load_demo()

    def _refresh_outputs(self) -> None:
        self.results_tab.refresh()
        self.replay_tab.refresh()
        self.type_identification_tab.refresh_from_results()
        self.parameters_tab.update_detected_type()
        if self.open_replay_after_simulation:
            self.open_replay_after_simulation = False
            self.tabs.setCurrentWidget(self.replay_tab)

    def run_demo_scenario(self, scenario_name: str) -> None:
        self.data_tab.scenario_combo.setCurrentText(scenario_name)
        self.data_tab.load_selected_scenario()
        self.preprocessing_tab.merge()
        self.type_identification_tab.method_combo.setCurrentText("centroid_model")
        self.type_identification_tab.threshold_spin.setValue(0.34)
        self.type_identification_tab.confirmation_spin.setValue(2)
        self.parameters_tab.override_checkbox.setChecked(False)
        self.tabs.setCurrentWidget(self.simulation_tab)
        self.open_replay_after_simulation = True
        self.simulation_tab.run_simulation()

    def load_demo(self) -> None:
        uav_df, platform_df, unified_df, results_df, metrics = build_demo_dataset(self.project_root)
        self.state.uav_df = uav_df
        self.state.platform_df = platform_df
        self.state.unified_df = unified_df
        self.state.results_df = results_df
        self.state.metrics = metrics
        self.state.reference_df = pd.read_csv(self.project_root / "datasets" / "reference" / "reference_trajectory_features.csv")
        self.data_tab.uav_model.set_dataframe(uav_df.head(500))
        self.data_tab.platform_model.set_dataframe(platform_df.head(500))
        self.data_tab.log.append("Тестовый режим: загружены демонстрационные траектории БПЛА и платформы")
        self.preprocessing_tab.model.set_dataframe(unified_df.head(500))
        self.preprocessing_tab.log.append(f"Тестовый обработанный набор сформирован: {len(unified_df)} строк")
        self.results_tab.refresh()
        self.replay_tab.refresh()
        self.type_identification_tab.load_reference()
        self.type_identification_tab.refresh_from_results()
        self.parameters_tab.update_detected_type()
        self.tabs.setCurrentWidget(self.results_tab)
