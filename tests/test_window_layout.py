from __future__ import annotations

import os
import unittest
from datetime import datetime, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QScrollArea

from audio.transcription import TranscriptSegment
from interface.window import MainWindow


class MainWindowLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        application = QApplication.instance()
        cls.application = (
            application if isinstance(application, QApplication) else QApplication([])
        )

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

    def test_application_uses_consistent_light_palette(self) -> None:
        window = MainWindow()
        try:
            palette = self.application.palette()
            self.assertEqual(self.application.style().objectName().lower(), "fusion")
            self.assertEqual(
                palette.color(QPalette.ColorRole.Window).name(),
                "#f8fafc",
            )
            self.assertEqual(
                palette.color(QPalette.ColorRole.Text).name(),
                "#101828",
            )
        finally:
            window.close()

    def test_transcription_notice_discloses_gemini_audio_streaming(self) -> None:
        window = MainWindow()
        try:
            self.assertIn("Gemini Live API", window.listen_button.toolTip())
            self.assertIn("does not save audio", window.listen_button.toolTip())
            self.assertIn("$0.0064", window.transcription_usage_label.toolTip())
        finally:
            window.close()

    def test_persian_and_mixed_transcript_blocks_use_rtl_layout(self) -> None:
        window = MainWindow()
        try:
            for language, text in (
                ("Persian (فارسی)", "سلام کلاس"),
                ("Mixed (فارسی + English)", "سلام, this is a test"),
            ):
                window._transcription_segment_ready(
                    TranscriptSegment(datetime.now(timezone.utc), language, text)
                )
                block = window.transcription_view.document().lastBlock()
                self.assertEqual(
                    block.blockFormat().layoutDirection(),
                    Qt.LayoutDirection.RightToLeft,
                )

            plain_text = window.transcription_view.toPlainText()
            self.assertIn("سلام کلاس", plain_text)
            self.assertIn("سلام, this is a test", plain_text)
            self.assertIn("\u2066", plain_text)
            self.assertIn("\u2069", plain_text)
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
