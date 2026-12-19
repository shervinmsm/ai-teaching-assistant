from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from datetime import datetime, timezone
from time import monotonic, sleep
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QScrollArea

from ai.assistant import AssistantReply
from ai.context import AssistantReference
from audio.transcription import TranscriptSegment
from knowledge.indexer import DocumentChunk, VisionProgress
from knowledge.search import SearchMatch
from interface.window import MainWindow


class MainWindowLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        application = QApplication.instance()
        cls.application = (
            application if isinstance(application, QApplication) else QApplication([])
        )

    def _create_window(self) -> MainWindow:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        root = Path(temporary_directory.name)
        with (
            patch("interface.window.DOCUMENTS_DIRECTORY", root / "documents"),
            patch(
                "knowledge.indexer.default_cache_path",
                return_value=root / "index.json",
            ),
        ):
            window = MainWindow()
        deadline = monotonic() + 5.0
        while (
            "PDF(s) found" not in window.document_status_label.text()
            and monotonic() < deadline
        ):
            self.application.processEvents()
            sleep(0.01)
        self.assertIn("PDF(s) found", window.document_status_label.text())
        return window

    def test_listening_button_stays_visible_when_content_scrolls(self) -> None:
        window = self._create_window()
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

    def test_performance_panel_can_disable_detailed_collection(self) -> None:
        window = self._create_window()
        try:
            self.assertTrue(window.performance_diagnostics_checkbox.isChecked())
            self.assertTrue(window.performance_labels["capture"].text())

            window.performance_diagnostics_checkbox.setChecked(False)
            self.application.processEvents()

            self.assertFalse(window.performance_diagnostics.snapshot()["enabled"])
            self.assertEqual(
                window.performance_labels["capture"].text(),
                "Diagnostics disabled",
            )
        finally:
            window.close()

    def test_pdf_analysis_displays_page_progress(self) -> None:
        window = self._create_window()
        try:
            window._document_status_changed("Analyzing confirmed PDF pages with Gemini...")
            self.assertFalse(window.document_progress_bar.isHidden())
            self.assertEqual(window.document_progress_bar.minimum(), 0)
            self.assertEqual(window.document_progress_bar.maximum(), 0)

            window._document_progress_changed(
                VisionProgress(
                    completed_pages=3,
                    total_pages=8,
                    input_tokens=100,
                    output_tokens=200,
                    cost_usd=0.01,
                    cost_is_estimated=False,
                    batch_number=1,
                    batch_count=2,
                )
            )
            window._document_status_changed(
                "Gemini vision: 3/8 page(s) analyzed · batch 1/2 · paid-tier cost estimate $0.0100"
            )

            self.assertFalse(window.document_progress_bar.isHidden())
            self.assertEqual(window.document_progress_bar.maximum(), 8)
            self.assertEqual(window.document_progress_bar.value(), 3)
            self.assertIn("3/8", window.document_progress_bar.format())

            window._document_status_changed("2 PDF(s) found · 8 searchable passage(s)")
            self.assertTrue(window.document_progress_bar.isHidden())
        finally:
            window.close()

    def test_application_uses_consistent_light_palette(self) -> None:
        window = self._create_window()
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
        window = self._create_window()
        try:
            self.assertIn("Gemini Live API", window.listen_button.toolTip())
            self.assertIn("does not save audio", window.listen_button.toolTip())
            self.assertIn("$0.0064", window.transcription_usage_label.toolTip())
            self.assertTrue(window.wake_word_enabled_checkbox.isEnabled())
            self.assertFalse(window.wake_word_enabled_checkbox.isChecked())
            self.assertTrue(window.manual_activation_button.isEnabled())
            self.assertIn("Wake detection", window.wake_word_enabled_checkbox.toolTip())
            self.assertIn("Off", window.wake_word_status_label.text())
        finally:
            window.close()

    def test_socks5_proxy_settings_are_available_and_credentials_are_masked(self) -> None:
        window = self._create_window()
        try:
            self.assertFalse(window.socks5_proxy_checkbox.isChecked())
            self.assertEqual(window.socks5_proxy_port_input.value(), 1080)
            self.assertEqual(
                window.socks5_proxy_password_input.echoMode(),
                window.socks5_proxy_password_input.EchoMode.Password,
            )
            self.assertIn("proxy", window.socks5_proxy_status_label.text().lower())
        finally:
            window.close()

    def test_manual_activation_prepares_existing_question_input(self) -> None:
        window = self._create_window()
        try:
            window._manual_assistant_activation()
            self.assertIn("Manually activated", window.wake_word_activation_label.text())
            self.assertIn("enter your question", window.wake_word_activation_label.text())
        finally:
            window.close()

    def test_wake_capture_does_not_start_continuous_gemini_transcription(self) -> None:
        window = self._create_window()
        try:
            window._wake_word_enabled = True
            window._voice_interaction_enabled = True
            window._capture_state_changed(True, 16_000, True)

            self.assertFalse(window._transcription_stream_active)
            self.assertFalse(window.transcription_service._capture_active)
            self.assertEqual(window.listen_button.text(), "Start listening")
        finally:
            window.close()

    def test_persian_and_mixed_transcript_blocks_use_rtl_layout(self) -> None:
        window = self._create_window()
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

    def test_selecting_a_document_match_shows_exact_reference_and_passage(self) -> None:
        window = self._create_window()
        try:
            match = SearchMatch(
                chunk=DocumentChunk(
                    chunk_id="biology.pdf:2:1",
                    document_path="biology.pdf",
                    document_name="biology.pdf",
                    page_number=2,
                    heading="Cellular Respiration",
                    text="Cells release energy through respiration.",
                ),
                score=2.5,
            )
            window._document_matches_changed((match,))

            self.assertIn("biology.pdf · Page 2", window.document_passage_view.toPlainText())
            self.assertIn(
                "Cellular Respiration",
                window.document_passage_view.toPlainText(),
            )
            self.assertIn(
                "Cells release energy through respiration.",
                window.document_passage_view.toPlainText(),
            )
        finally:
            window.close()

    def test_assistant_panel_sends_questions_and_displays_verified_references(self) -> None:
        window = self._create_window()
        try:
            window.assistant_question_input.setPlainText("Explain cellular energy.")
            with patch.object(window.assistant_service, "ask", return_value=True) as ask:
                window._send_assistant_question()

            ask.assert_called_once()
            self.assertEqual(ask.call_args.args[0], "Explain cellular energy.")
            self.assertIn("You: Explain cellular energy.", window.assistant_conversation_view.toPlainText())

            window._assistant_answer_ready(
                AssistantReply(
                    question="Explain cellular energy.",
                    answer="Cells use nutrients to produce usable energy [1].",
                    references=(
                        AssistantReference(
                            "S1",
                            "biology.pdf",
                            8,
                            "Cellular Energy",
                            "Cells convert nutrients into energy.",
                        ),
                    ),
                )
            )
            conversation = window.assistant_conversation_view.toPlainText()
            self.assertIn("Cells use nutrients to produce usable energy [1].", conversation)
            self.assertIn("biology.pdf · Page 8 · Cellular Energy", conversation)

            window._clear_assistant_conversation()
            self.assertEqual(window.assistant_conversation_view.toPlainText(), "")
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
