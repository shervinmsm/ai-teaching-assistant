from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QScrollArea

from interface.window import MainWindow


class MainWindowLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_listening_button_stays_visible_when_content_scrolls(self) -> None:
        window = MainWindow()
        try:
            window.resize(750, 650)
            window.show()
            self.application.processEvents()

            scroll_area = window.findChild(QScrollArea, "contentScrollArea")
            central_widget = window.centralWidget()
            self.assertIsNotNone(scroll_area)
            self.assertIsNotNone(central_widget)
            assert scroll_area is not None
            assert central_widget is not None
            self.assertTrue(window.listen_button.isVisible())
            self.assertLessEqual(
                window.listen_button.geometry().bottom(),
                central_widget.rect().bottom(),
            )
            self.assertGreater(scroll_area.verticalScrollBar().maximum(), 0)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
