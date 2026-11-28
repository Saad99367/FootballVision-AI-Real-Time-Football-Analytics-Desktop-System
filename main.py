"""FootballVision AI — Application Entrypoint.

Launch with:
    python main.py
"""

from __future__ import annotations

import os
import sys
from PySide6.QtWidgets import QApplication

from gui.main_window import MainWindow
from utils.logger import setup_logger


def main() -> int:
    """Initialize logging, dark QSS theme, and PySide6 MainWindow."""
    logger = setup_logger()
    logger.info("Starting FootballVision AI desktop application")

    app = QApplication(sys.argv)
    app.setApplicationName("FootballVision AI")

    qss_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "styles.qss")
    if os.path.exists(qss_path):
        with open(qss_path, "r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())

    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "configs", "settings.yaml"
    )
    window = MainWindow(config_path=config_path)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
