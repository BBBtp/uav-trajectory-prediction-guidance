from __future__ import annotations

import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from app.ui.labels import result_column_label, source_mode_label, status_label, tracking_reason_label, type_label


class PandasTableModel(QAbstractTableModel):
    """Qt-модель для отображения pandas DataFrame."""

    def __init__(self, dataframe: pd.DataFrame | None = None) -> None:
        super().__init__()
        self._df = dataframe if dataframe is not None else pd.DataFrame()

    def set_dataframe(self, dataframe: pd.DataFrame) -> None:
        self.beginResetModel()
        self._df = dataframe.copy()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._df.columns)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> object:
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        value = self._df.iat[index.row(), index.column()]
        column = str(self._df.columns[index.column()])
        if column in {"detected_uav_type", "effective_uav_type", "candidate_uav_type", "nearest_reference_type", "uav_type"}:
            return type_label(value)
        if column == "type_status":
            return status_label(value)
        if column == "reference_source_mode":
            return source_mode_label(value)
        if column == "tracking_loss_reason":
            return tracking_reason_label(value)
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole) -> object:
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return result_column_label(self._df.columns[section])
        return str(section + 1)
