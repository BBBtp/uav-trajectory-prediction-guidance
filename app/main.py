from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    # Важно: научные библиотеки загружаются до PySide6, чтобы обойти конфликт import-hook shiboken6 с six/dateutil.
    import matplotlib.dates  # noqa: F401
    import pandas  # noqa: F401
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("UAV Trajectory Desktop")
    demo_mode = "--demo" in sys.argv
    window = MainWindow(project_root, demo_mode=demo_mode)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
