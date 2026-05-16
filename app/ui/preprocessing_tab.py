from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.preprocessing import merge_real_trajectories
from app.ui.app_state import AppState
from app.visualization.table_model import PandasTableModel


class PreprocessingTab(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.dt = QDoubleSpinBox()
        self.dt.setRange(0.01, 10.0)
        self.dt.setDecimals(3)
        self.dt.setValue(0.1)
        self.model = PandasTableModel()
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        merge_button = QPushButton("Синхронизировать и сформировать обработанный набор")
        save_button = QPushButton("Сохранить обработанный CSV")
        merge_button.clicked.connect(self.merge)
        save_button.clicked.connect(self.save_processed)
        controls.addWidget(QLabel("dt, с"))
        controls.addWidget(self.dt)
        controls.addWidget(merge_button)
        controls.addWidget(save_button)
        layout.addLayout(controls)
        table = QTableView()
        table.setModel(self.model)
        layout.addWidget(table, 1)
        layout.addWidget(self.log)

    def merge(self) -> None:
        try:
            if self.state.uav_df is None or self.state.platform_df is None:
                raise ValueError("Сначала загрузите траекторию БПЛА и платформы")
            self.state.unified_df = merge_real_trajectories(
                self.state.uav_df,
                self.state.platform_df,
                self.dt.value(),
                self.state.uav_type_id,
            )
            self.model.set_dataframe(self.state.unified_df.head(500))
            self.log.append(f"Обработанный набор сформирован: {len(self.state.unified_df)} строк")
        except Exception as exc:
            self.log.append(f"Ошибка предобработки: {exc}")

    def save_processed(self) -> None:
        try:
            if self.state.unified_df is None:
                raise ValueError("Нет обработанного датасета")
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить обработанный CSV", "datasets/processed/unified_dataset.csv", "CSV (*.csv)")
            if path:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                self.state.unified_df.to_csv(path, index=False)
                self.log.append(f"Сохранено: {path}")
        except Exception as exc:
            self.log.append(f"Ошибка сохранения: {exc}")
