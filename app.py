"""Launch the ClassroomAI desktop application."""

import sys

from PySide6.QtWidgets import QApplication

from config import APP_NAME
from interface.window import MainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName(APP_NAME)

    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    sys.exit(main())
