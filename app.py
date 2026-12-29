"""SnapType entry point:  python app.py"""

from __future__ import annotations

import sys

from snaptype.winutil import ensure_dpi_awareness

# Must happen before QApplication exists so Qt and mss agree on physical pixels.
ensure_dpi_awareness()

from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QFont  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from snaptype.main_window import MainWindow  # noqa: E402
from snaptype.theme import GLOBAL_QSS, ui_font  # noqa: E402


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName("SnapType")
    app.setApplicationDisplayName("SnapType")
    app.setOrganizationName("SnapType")
    app.setStyle("Fusion")
    app.setFont(ui_font(13, QFont.Weight.Normal))
    app.setStyleSheet(GLOBAL_QSS)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
