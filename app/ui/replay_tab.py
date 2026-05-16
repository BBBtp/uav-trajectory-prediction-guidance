from __future__ import annotations

from PySide6.QtCore import QTimer
from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QSpinBox, QTextEdit, QVBoxLayout, QWidget
from PySide6.QtCore import Qt

from app.ui.app_state import AppState
from app.ui.labels import type_label
from app.visualization.replay_plot import ReplayPlot


class ReplayTab(QWidget):
    def __init__(self, state: AppState) -> None:
        super().__init__()
        self.state = state
        self.plot = ReplayPlot()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._next_frame)
        self.index = 0
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.speed = QSpinBox()
        self.show_full_path = QCheckBox("Показывать полную траекторию")
        self.show_full_path.setChecked(True)
        self.show_full_path.stateChanged.connect(lambda _state: self._draw())
        self.presentation_mode = QCheckBox("Презентационный режим")
        self.presentation_mode.stateChanged.connect(lambda _state: self._draw())
        self.status = QLabel("Нет результатов")
        self.help_box = QTextEdit()
        self.help_box.setReadOnly(True)
        self.help_box.setMaximumHeight(72)
        self.help_box.setText(
            "Этапы алгоритма: измерение -> сглаживание -> идентификация типа -> прогноз -> коррекция -> команды.\n"
            "Синяя точка — текущее положение БПЛА; зеленая — платформа; красный крест — прогноз БПЛА. "
            "Красная пунктирная цепочка показывает прогноз k+1...k+p, красная линия — направление сближения, серая пунктирная — текущую линию визирования."
        )
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        play = QPushButton("Пуск")
        pause = QPushButton("Пауза")
        reset = QPushButton("Сброс")
        step = QPushButton("Шаг")
        export_frame = QPushButton("Экспорт кадра")
        play.clicked.connect(self.play)
        pause.clicked.connect(self.pause)
        reset.clicked.connect(self.reset)
        step.clicked.connect(self._next_frame)
        export_frame.clicked.connect(self.export_frame)
        self.speed.setRange(1, 20)
        self.speed.setValue(5)
        self.speed.setSuffix("x")
        self.slider.valueChanged.connect(self._slider_changed)
        controls.addWidget(play)
        controls.addWidget(pause)
        controls.addWidget(reset)
        controls.addWidget(step)
        controls.addWidget(QLabel("Скорость"))
        controls.addWidget(self.speed)
        controls.addWidget(self.show_full_path)
        controls.addWidget(self.presentation_mode)
        controls.addWidget(export_frame)
        controls.addWidget(self.status, 1)
        layout.addLayout(controls)
        layout.addWidget(self.help_box)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.slider)

    def refresh(self) -> None:
        count = 0 if self.state.results_df is None else len(self.state.results_df)
        self.slider.setRange(0, max(count - 1, 0))
        self.index = min(self.index, max(count - 1, 0))
        self.slider.setValue(self.index)
        self._draw()

    def play(self) -> None:
        if self.state.results_df is None or self.state.results_df.empty:
            self.refresh()
            return
        interval_ms = max(20, int(250 / self.speed.value()))
        self.timer.start(interval_ms)

    def pause(self) -> None:
        self.timer.stop()

    def reset(self) -> None:
        self.pause()
        self.index = 0
        self.slider.setValue(0)
        self._draw()

    def _next_frame(self) -> None:
        if self.state.results_df is None or self.state.results_df.empty:
            self.pause()
            self.refresh()
            return
        step = self.speed.value()
        self.index = min(self.index + step, len(self.state.results_df) - 1)
        self.slider.setValue(self.index)
        self._draw()
        if self.index >= len(self.state.results_df) - 1:
            self.pause()

    def _slider_changed(self, value: int) -> None:
        self.index = value
        self._draw()

    def _draw(self) -> None:
        results = self.state.results_df
        self.plot.plot_frame(
            results,
            self.index,
            show_full_path=self.show_full_path.isChecked(),
            presentation_mode=self.presentation_mode.isChecked(),
        )
        if results is None or results.empty:
            self.status.setText("Нет результатов")
            return
        row = results.iloc[self.index]
        self.status.setText(
            f"Шаг {self.index + 1}/{len(results)} | t={row['time']:.1f} c | "
            f"тип={type_label(row['effective_uav_type'])} | принадлежность={row['type_confidence']:.3f}"
        )

    def export_frame(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт текущего кадра", "results/exports/replay_frame.png", "PNG (*.png)")
        if not path:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.plot.figure.savefig(path, dpi=180)
