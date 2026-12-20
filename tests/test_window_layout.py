from __future__ import annotations

import os
from pathlib import Path
from queue import Queue
import tempfile
import unittest
from datetime import datetime, timezone
from time import monotonic, sleep
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QScrollArea,
    QToolButton,
    QWidget,
)

from ai.assistant import AssistantReply
from ai.context import AssistantReference
from audio.transcription import TranscriptSegment
from audio.wake_word import VoiceInteractionState
from knowledge.indexer import DocumentChunk, VisionProgress
from knowledge.search import SearchMatch
from interface.window import MainWindow
from interface.settings import (
    APPLICATION_SETTINGS_KEYS,
    ApplicationSettings,
    PDF_CONTEXT_ENABLED_KEY,
    load_application_settings,
    load_pdf_context_enabled,
    save_application_settings,
    save_pdf_context_enabled,
)


class MainWindowLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        application = QApplication.instance()
        cls.application = (
            application if isinstance(application, QApplication) else QApplication([])
        )

    def _create_window(
        self,
        application_settings: ApplicationSettings | None = None,
    ) -> MainWindow:
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        save_settings_patcher = patch(
            "interface.window.save_application_settings"
        )
        save_settings_patcher.start()
        self.addCleanup(save_settings_patcher.stop)
        root = Path(temporary_directory.name)
        with (
            patch("interface.window.DOCUMENTS_DIRECTORY", root / "documents"),
            patch(
                "interface.window.load_application_settings",
                return_value=application_settings or ApplicationSettings(),
            ),
            patch(
                "interface.window.load_pdf_context_enabled",
                return_value=True,
            ),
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

    def _prepare_speech_watchdog(
        self,
        window: MainWindow,
        *,
        duration_seconds: float,
        turn_id: int = 8,
        generation: int = 3,
    ) -> None:
        window._voice_interaction_enabled = True
        window._voice_turn_active = True
        window._active_voice_turn_id = turn_id
        window._active_speech_generation = generation
        window._speech_audio_duration_seconds = duration_seconds
        window._speech_playback_seen = True
        window._speech_playback_completed = False
        window._playback_active = True
        window._voice_speaking = True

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

    def test_major_sections_are_collapsible(self) -> None:
        window = self._create_window()
        try:
            conversation_toggle = window.findChild(
                QToolButton,
                "conversationToggle",
            )
            settings_toggle = window.findChild(QToolButton, "settingsToggle")
            settings_content = window.findChild(QGroupBox, "settingsContent")
            assert conversation_toggle is not None
            assert settings_toggle is not None
            assert settings_content is not None

            self.assertTrue(conversation_toggle.isChecked())
            self.assertFalse(settings_toggle.isChecked())
            self.assertTrue(settings_content.isHidden())

            for object_name in (
                "audioSettingsGroup",
                "wakeWordSettingsGroup",
                "documentSettingsGroup",
                "assistantPreferencesSettingsGroup",
                "performanceSettingsGroup",
            ):
                settings_group = window.findChild(QGroupBox, object_name)
                assert settings_group is not None
                self.assertFalse(settings_group.isVisible())

            settings_toggle.setChecked(True)
            self.application.processEvents()
            self.assertFalse(settings_content.isHidden())
            self.assertEqual(
                settings_toggle.arrowType(),
                Qt.ArrowType.DownArrow,
            )

            settings_toggle.setChecked(False)
            self.application.processEvents()
            self.assertTrue(settings_content.isHidden())
            self.assertEqual(
                settings_toggle.arrowType(),
                Qt.ArrowType.RightArrow,
            )
        finally:
            window.close()

    def test_conversation_appears_before_collapsed_settings(self) -> None:
        window = self._create_window()
        try:
            content_surface = window.findChild(QWidget, "contentSurface")
            assert content_surface is not None
            content_layout = content_surface.layout()
            assert content_layout is not None
            section_names = (
                "conversationSection",
                "settingsSection",
            )
            section_indices: list[int] = []
            for section_name in section_names:
                section = window.findChild(QWidget, section_name)
                assert section is not None
                section_indices.append(content_layout.indexOf(section))
            self.assertNotIn(-1, section_indices)
            self.assertEqual(section_indices, sorted(section_indices))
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
            self.assertTrue(window.wake_word_enabled_checkbox.isChecked())
            self.assertTrue(window._wake_word_enabled)
            self.assertTrue(window.manual_activation_button.isEnabled())
            self.assertIn("Wake detection", window.wake_word_enabled_checkbox.toolTip())
            self.assertIn(
                "wake-word",
                window.wake_word_status_label.text().lower(),
            )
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
            window.wake_word_enabled_checkbox.setChecked(False)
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

    def test_new_voice_turn_cancels_the_previous_turn(self) -> None:
        window = self._create_window()
        try:
            window._voice_interaction_enabled = True
            window._voice_turn_active = True
            window._active_voice_turn_id = 4
            window._latest_voice_turn_id = 4
            window._speech_playback_completed = True
            with (
                patch.object(window.transcription_service, "cancel_question_transcription") as cancel_transcription,
                patch.object(window.assistant_service, "cancel_pending") as cancel_assistant,
                patch.object(window.speech_service, "cancel") as cancel_speech,
            ):
                window._voice_question_started(5)

            cancel_transcription.assert_called_once()
            cancel_assistant.assert_called_once()
            cancel_speech.assert_called_once()
            self.assertTrue(window._voice_turn_active)
            self.assertEqual(window._active_voice_turn_id, 5)
            self.assertFalse(window._speech_playback_completed)
        finally:
            window.close()

    def test_stale_voice_answer_and_speech_events_are_discarded(self) -> None:
        window = self._create_window()
        try:
            window._voice_interaction_enabled = True
            window._voice_turn_active = True
            window._active_voice_turn_id = 8
            window._latest_voice_turn_id = 8
            window._active_speech_generation = 3
            original_text = window.assistant_conversation_view.toPlainText()
            with patch.object(window.speech_service, "speak") as speak:
                window._assistant_answer_ready(
                    AssistantReply(
                        question="Old question",
                        answer="Stale answer",
                        references=(),
                        request_id=7,
                    )
                )
            speak.assert_not_called()
            self.assertEqual(
                window.assistant_conversation_view.toPlainText(),
                original_text,
            )

            with patch.object(window.audio_manager, "queue_audio") as queue_audio:
                window._speech_audio_chunk_ready(
                    np.ones(8, dtype=np.float32),
                    24_000,
                    7,
                    2,
                )
            queue_audio.assert_not_called()
            window._speech_failed("Stale speech error", 7, 2)
            self.assertTrue(window._voice_turn_active)
            self.assertEqual(window._active_voice_turn_id, 8)
            with patch.object(
                window.speech_service,
                "finish_turn",
                return_value=True,
            ) as finish_turn:
                window._assistant_answer_ready(
                    AssistantReply(
                        question="Current question",
                        answer="Current answer",
                        references=(),
                        request_id=8,
                    )
                )
            finish_turn.assert_called_once_with(8, 3)
            self.assertIn(
                "Current answer",
                window.assistant_conversation_view.toPlainText(),
            )
        finally:
            window.close()

    def test_six_second_speech_is_not_timed_out_after_five_seconds(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
            ):
                window._speech_generation_completed(8, 3)
                self.assertEqual(window._speech_completion_deadline, 107.0)
                clock = 105.0
                window._check_speech_playback_completion()

            self.assertTrue(window._voice_turn_active)
            self.assertNotIn(
                "Speech error",
                window.assistant_conversation_view.toPlainText(),
            )
        finally:
            window.close()

    def test_short_speech_keeps_the_existing_five_second_watchdog(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=2.0)
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
            ):
                window._speech_generation_completed(8, 3)

            self.assertEqual(window._speech_completion_deadline, 105.0)
        finally:
            window.close()

    def test_speech_chunk_duration_is_accumulated(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=0.0)
            window.output_device_combo.addItem("Fake output", 1)
            window.output_device_combo.setCurrentIndex(
                window.output_device_combo.count() - 1
            )
            with (
                patch.object(window.audio_manager, "select_output_device"),
                patch.object(window.audio_manager, "queue_audio"),
            ):
                window._speech_audio_chunk_ready(
                    np.ones(24_000, dtype=np.float32),
                    24_000,
                    8,
                    3,
                )
                window._speech_audio_chunk_ready(
                    np.ones(12_000, dtype=np.float32),
                    24_000,
                    8,
                    3,
                )

            self.assertEqual(window._speech_audio_duration_seconds, 1.5)
        finally:
            window.close()

    def test_long_speech_finishes_after_its_actual_duration(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
            ):
                window._speech_generation_completed(8, 3)
                clock = 106.5
                window._speech_playback_completed = True
                with (
                    patch.object(window.audio_manager, "stop_playback"),
                    patch.object(
                        window.wake_word_service,
                        "return_to_wake_listening",
                    ),
                ):
                    window._check_speech_playback_completion()

            self.assertFalse(window._voice_turn_active)
            self.assertNotIn(
                "Speech error",
                window.assistant_conversation_view.toPlainText(),
            )
        finally:
            window.close()

    def test_gui_does_not_finish_when_playback_becomes_temporarily_inactive(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
                patch.object(window, "_finish_voice_turn") as finish_turn,
                patch.object(window.audio_manager, "end_audio_stream"),
            ):
                window._speech_generation_completed(8, 3)
                window._playback_active = False
                window._check_speech_playback_completion()

            finish_turn.assert_not_called()
            self.assertTrue(window._voice_turn_active)
        finally:
            window.close()

    def test_explicit_playback_finished_completes_the_voice_turn(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            window._speech_generation_finished = True
            with (
                patch.object(window._speech_completion_timer, "stop"),
                patch.object(window, "_finish_voice_turn") as finish_turn,
            ):
                window._speech_playback_finished(8, 3)

            finish_turn.assert_called_once()
            self.assertTrue(window._speech_playback_completed)
        finally:
            window.close()

    def test_stale_explicit_playback_finished_is_ignored(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            window._speech_generation_finished = True
            with patch.object(window, "_finish_voice_turn") as finish_turn:
                window._speech_playback_finished(7, 2)

            finish_turn.assert_not_called()
            self.assertFalse(window._speech_playback_completed)
        finally:
            window.close()

    def test_speech_that_never_starts_times_out(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=0.0)
            window._speech_playback_seen = False
            window._playback_active = False
            window._voice_speaking = False
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
                patch.object(window, "_finish_voice_turn") as finish_turn,
            ):
                window._speech_generation_completed(8, 3)
                clock = 105.0
                window._check_speech_playback_completion()

            finish_turn.assert_called_once()
            self.assertIn(
                "Gemini generated speech, but the selected audio output did not play it.",
                finish_turn.call_args.args[1],
            )
        finally:
            window.close()

    def test_stuck_speech_playback_times_out_after_duration_and_grace(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(window, duration_seconds=6.0)
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start"),
                patch.object(window, "_finish_voice_turn") as finish_turn,
            ):
                window._speech_generation_completed(8, 3)
                clock = 106.9
                window._check_speech_playback_completion()
                finish_turn.assert_not_called()
                clock = 107.0
                window._check_speech_playback_completion()

            finish_turn.assert_called_once()
        finally:
            window.close()

    def test_stale_speech_completion_cannot_end_newer_request(self) -> None:
        window = self._create_window()
        try:
            self._prepare_speech_watchdog(
                window,
                duration_seconds=6.0,
                turn_id=8,
                generation=3,
            )
            clock = 100.0
            with (
                patch("interface.window.monotonic", side_effect=lambda: clock),
                patch.object(window._speech_completion_timer, "start") as start_timer,
            ):
                window._speech_generation_completed(7, 2)
                start_timer.assert_not_called()
                self.assertFalse(window._speech_generation_finished)

                window._speech_generation_completed(8, 3)
                start_timer.assert_called_once()
                self.assertEqual(window._speech_completion_deadline, 107.0)
                clock = 107.0
                window._speech_generation_completed(7, 2)

            self.assertTrue(window._voice_turn_active)
            self.assertEqual(window._active_voice_turn_id, 8)
            self.assertEqual(window._active_speech_generation, 3)
        finally:
            window.close()

    def test_audio_input_queue_overflow_is_reported_explicitly(self) -> None:
        window = self._create_window()
        try:
            overflow_queue: Queue[tuple[np.ndarray, int]] = Queue(maxsize=1)
            overflow_queue.put((np.ones(1, dtype=np.float32), 24_000))
            errors: list[str] = []
            window.audio_manager.error_occurred.connect(errors.append)
            with patch.object(window.audio_manager, "_audio_queue", overflow_queue):
                window.audio_manager.queue_audio(
                    np.ones(1, dtype=np.float32),
                    24_000,
                )

            self.assertIn(
                "Audio input queue is full; the chunk was dropped.",
                errors,
            )
        finally:
            window.close()

    def test_voice_turn_completion_and_cancellation_resume_wake_listening(self) -> None:
        window = self._create_window()
        try:
            window._voice_interaction_enabled = True
            window._voice_turn_active = True
            window._active_voice_turn_id = 11
            with patch.object(
                window.wake_word_service,
                "return_to_wake_listening",
            ) as resume_wake:
                window._finish_voice_turn(
                    VoiceInteractionState.WAKE_WORD_LISTENING,
                    "Answer finished.",
                )
            resume_wake.assert_called_once_with(11)

            window._voice_turn_active = True
            window._active_voice_turn_id = 12
            scheduled_callbacks: list[object] = []

            def capture_callback(delay: int, callback: object) -> None:
                del delay
                scheduled_callbacks.append(callback)

            with (
                patch(
                    "interface.window.QTimer.singleShot",
                    side_effect=capture_callback,
                ),
                patch.object(
                    window.wake_word_service,
                    "return_to_wake_listening",
                ) as resume_wake,
            ):
                window._finish_voice_turn(
                    VoiceInteractionState.ERROR,
                    "Transient failure.",
                )
                self.assertEqual(len(scheduled_callbacks), 1)
                callback = scheduled_callbacks[0]
                assert callable(callback)
                callback()
            resume_wake.assert_called_once_with(12)

            window._voice_turn_active = True
            window._active_voice_turn_id = 13
            with (
                patch.object(
                    window.transcription_service,
                    "cancel_question_transcription",
                ) as cancel_transcription,
                patch.object(
                    window.assistant_service,
                    "cancel_pending",
                ) as cancel_assistant,
                patch.object(window.speech_service, "cancel") as cancel_speech,
                patch.object(
                    window.wake_word_service,
                    "return_to_wake_listening",
                ) as resume_wake,
            ):
                window._stop_voice_response()
            cancel_transcription.assert_called_once()
            cancel_assistant.assert_called_once()
            cancel_speech.assert_called_once()
            resume_wake.assert_called_once_with(13)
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
            window.resize(750, 650)
            window.show()
            self.application.processEvents()

            self.assertGreaterEqual(
                window.assistant_status_label.geometry().top(),
                window.assistant_question_input.geometry().bottom(),
            )

            window._transcription_segment_ready(
                TranscriptSegment(
                    datetime.now(timezone.utc),
                    "English",
                    "Lecture context.",
                )
            )
            window.assistant_question_input.setPlainText("Explain cellular energy.")
            with patch.object(
                window.assistant_service,
                "ask",
                return_value=True,
            ) as ask:
                window._send_assistant_question()

            ask.assert_called_once()
            self.assertEqual(ask.call_args.args[0], "Explain cellular energy.")
            conversation = window.assistant_conversation_view.toPlainText()
            self.assertIn("Question: Explain cellular energy.", conversation)
            self.assertEqual(conversation.count("Question: Explain cellular energy."), 1)
            self.assertLess(
                conversation.index("Lecture:"),
                conversation.index("Question:"),
            )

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
            self.assertIn("Gemini: Cells use nutrients to produce usable energy [1].", conversation)
            self.assertIn("biology.pdf · Page 8 · Cellular Energy", conversation)
            self.assertLess(
                conversation.index("Question:"),
                conversation.index("Gemini:"),
            )

            window._clear_assistant_conversation()
            self.assertEqual(window.assistant_conversation_view.toPlainText(), "")
        finally:
            window.close()

    def test_incremental_voice_sentences_start_and_finish_one_turn(self) -> None:
        window = self._create_window()
        try:
            window._voice_interaction_enabled = True
            window._voice_turn_active = True
            window._active_voice_turn_id = 22
            window._active_assistant_generation = 33
            window._active_speech_generation = None

            with (
                patch.object(
                    window.speech_service,
                    "begin_turn",
                    return_value=91,
                ) as begin_turn,
                patch.object(
                    window.speech_service,
                    "enqueue_sentence",
                    return_value=True,
                ) as enqueue_sentence,
                patch.object(
                    window.speech_service,
                    "finish_turn",
                    return_value=True,
                ) as finish_turn,
            ):
                window._assistant_answer_sentence_ready(
                    "The first sentence.",
                    22,
                    33,
                )
                begin_turn.assert_called_once_with(22)
                enqueue_sentence.assert_called_once()
                window._assistant_answer_ready(
                    AssistantReply(
                        question="Explain this.",
                        answer="The first sentence.",
                        references=(),
                        request_id=22,
                        generation=33,
                    )
                )
                finish_turn.assert_called_once_with(22, 91)

            window._active_speech_generation = 91
            with patch.object(
                window.speech_service,
                "enqueue_sentence",
                return_value=False,
            ):
                window._assistant_answer_sentence_ready(
                    "This sentence could not be queued.",
                    22,
                    33,
                )
            self.assertTrue(window._voice_turn_active)
            self.assertEqual(window._active_voice_turn_id, 22)
        finally:
            window.close()

    def test_assistant_streams_chunks_then_replaces_with_resolved_answer(self) -> None:
        window = self._create_window()
        try:
            window._assistant_stream_started(None, 91)
            window._assistant_answer_chunk_ready(
                "Cells use nutrients ",
                None,
                91,
            )
            window._assistant_answer_chunk_ready(
                "for energy [S1].",
                None,
                91,
            )

            conversation = window.assistant_conversation_view.toPlainText()
            self.assertIn(
                "Gemini: Cells use nutrients for energy [S1].",
                conversation,
            )
            self.assertNotIn("Gemini: Cells use nutrients for energy [1].", conversation)

            window._assistant_answer_chunk_ready("Stale", None, 90)
            self.assertNotIn("Stale", conversation)

            window._assistant_answer_ready(
                AssistantReply(
                    question="Explain cellular energy.",
                    answer="Cells use nutrients for energy [1].",
                    references=(
                        AssistantReference(
                            "S1",
                            "biology.pdf",
                            8,
                            "Cellular Energy",
                            "Cells convert nutrients into energy.",
                        ),
                    ),
                    generation=91,
                )
            )
            conversation = window.assistant_conversation_view.toPlainText()
            self.assertIn(
                "Gemini: Cells use nutrients for energy [1].",
                conversation,
            )
            self.assertNotIn("[S1]", conversation)
            self.assertIn("biology.pdf · Page 8 · Cellular Energy", conversation)
        finally:
            window.close()

    def test_pdf_context_option_is_passed_to_assistant_requests(self) -> None:
        window = self._create_window()
        try:
            self.assertTrue(window.pdf_context_enabled_checkbox.isChecked())
            window.pdf_context_enabled_checkbox.setChecked(False)
            window.assistant_question_input.setPlainText("Answer without PDFs.")

            with patch.object(window.assistant_service, "ask", return_value=True) as ask:
                window._send_assistant_question()

            ask.assert_called_once()
            self.assertFalse(
                ask.call_args.kwargs["pdf_reading_enabled"]
            )
        finally:
            window.close()

    def test_pdf_context_setting_is_persisted_when_checkbox_changes(self) -> None:
        window = self._create_window()
        try:
            with patch(
                "interface.window.save_pdf_context_enabled"
            ) as save_setting:
                window.pdf_context_enabled_checkbox.setChecked(False)

            save_setting.assert_called_once_with(False)
            self.assertFalse(window.pdf_context_enabled_checkbox.isChecked())
        finally:
            window.close()

    def test_pdf_context_setting_loads_and_saves_with_qsettings(self) -> None:
        store = Mock()
        store.value.return_value = False
        store.status.return_value = QSettings.Status.NoError

        class FakeQSettings:
            Status = QSettings.Status

            def __new__(cls, organization: str, application: str) -> Mock:
                del cls, organization, application
                return store

        with patch("interface.settings.QSettings", FakeQSettings):
            self.assertFalse(load_pdf_context_enabled())
            save_pdf_context_enabled(False)

        store.value.assert_called_once_with(
            PDF_CONTEXT_ENABLED_KEY,
            True,
            type=bool,
        )
        store.setValue.assert_called_once_with(
            PDF_CONTEXT_ENABLED_KEY,
            False,
        )

    def test_application_settings_load_and_save_with_qsettings(self) -> None:
        values = {
            APPLICATION_SETTINGS_KEYS["input_device_index"]: 3,
            APPLICATION_SETTINGS_KEYS["output_device_index"]: 7,
            APPLICATION_SETTINGS_KEYS["diagnostics_enabled"]: False,
            APPLICATION_SETTINGS_KEYS["wake_word_enabled"]: False,
            APPLICATION_SETTINGS_KEYS["question_silence_timeout_seconds"]: 2.4,
            APPLICATION_SETTINGS_KEYS["tts_voice"]: "Puck",
            APPLICATION_SETTINGS_KEYS["tts_speed"]: 1.25,
            APPLICATION_SETTINGS_KEYS["tts_volume"]: 65,
            APPLICATION_SETTINGS_KEYS["voice_interruption_enabled"]: False,
            APPLICATION_SETTINGS_KEYS["language"]: "Persian (فارسی)",
            APPLICATION_SETTINGS_KEYS["response_style"]: "Balanced",
        }
        store = Mock()
        store.value.side_effect = (
            lambda key, default, type=None: values.get(key, default)
        )
        store.status.return_value = QSettings.Status.NoError

        class FakeQSettings:
            Status = QSettings.Status

            def __new__(cls, organization: str, application: str) -> Mock:
                del cls, organization, application
                return store

        with patch("interface.settings.QSettings", FakeQSettings):
            loaded = load_application_settings()
            save_application_settings(loaded)

        self.assertEqual(loaded.input_device_index, 3)
        self.assertEqual(loaded.output_device_index, 7)
        self.assertFalse(loaded.diagnostics_enabled)
        self.assertFalse(loaded.wake_word_enabled)
        self.assertEqual(loaded.question_silence_timeout_seconds, 2.4)
        self.assertEqual(loaded.tts_voice, "Puck")
        self.assertEqual(loaded.tts_speed, 1.25)
        self.assertEqual(loaded.tts_volume, 65)
        self.assertFalse(loaded.voice_interruption_enabled)
        self.assertEqual(loaded.language, "Persian (فارسی)")
        self.assertEqual(loaded.response_style, "Balanced")
        for key, value in values.items():
            store.setValue.assert_any_call(key, value)

    def test_application_settings_are_saved_on_close(self) -> None:
        window = self._create_window()
        closed = False
        try:
            window.input_device_combo.addItem("Fake input", 11)
            window.input_device_combo.setCurrentIndex(
                window.input_device_combo.count() - 1
            )
            window.output_device_combo.addItem("Fake output", 12)
            window.output_device_combo.setCurrentIndex(
                window.output_device_combo.count() - 1
            )
            window.performance_diagnostics_checkbox.setChecked(False)
            window.wake_word_enabled_checkbox.setChecked(False)
            window.question_silence_timeout_spinbox.setValue(2.4)
            window.tts_voice_combo.setCurrentText("Puck")
            window.tts_speed_spinbox.setValue(1.25)
            window.tts_volume_slider.setValue(65)
            window.voice_interruption_checkbox.setChecked(False)
            window.language_combo.setCurrentText("Persian (فارسی)")
            window.response_style_combo.setCurrentText("Balanced")

            with patch(
                "interface.window.save_application_settings"
            ) as save_settings:
                window.close()
            closed = True

            settings = save_settings.call_args.args[0]
            self.assertEqual(settings.input_device_index, 11)
            self.assertEqual(settings.output_device_index, 12)
            self.assertFalse(settings.diagnostics_enabled)
            self.assertFalse(settings.wake_word_enabled)
            self.assertEqual(settings.question_silence_timeout_seconds, 2.4)
            self.assertEqual(settings.tts_voice, "Puck")
            self.assertEqual(settings.tts_speed, 1.25)
            self.assertEqual(settings.tts_volume, 65)
            self.assertFalse(settings.voice_interruption_enabled)
            self.assertEqual(settings.language, "Persian (فارسی)")
            self.assertEqual(settings.response_style, "Balanced")
        finally:
            if not closed:
                window.close()

    def test_application_settings_are_applied_to_the_interface(self) -> None:
        window = self._create_window(
            ApplicationSettings(
                diagnostics_enabled=False,
                wake_word_enabled=False,
                question_silence_timeout_seconds=2.4,
                tts_voice="Puck",
                tts_speed=1.25,
                tts_volume=65,
                voice_interruption_enabled=False,
                language="Persian (فارسی)",
                response_style="Balanced",
            )
        )
        try:
            self.assertFalse(
                window.performance_diagnostics_checkbox.isChecked()
            )
            self.assertFalse(window.wake_word_enabled_checkbox.isChecked())
            self.assertEqual(
                window.question_silence_timeout_spinbox.value(),
                2.4,
            )
            self.assertEqual(window.tts_voice_combo.currentText(), "Puck")
            self.assertEqual(window.tts_speed_spinbox.value(), 1.25)
            self.assertEqual(window.tts_volume_slider.value(), 65)
            self.assertFalse(
                window.voice_interruption_checkbox.isChecked()
            )
            self.assertEqual(
                window.language_combo.currentText(),
                "Persian (فارسی)",
            )
            self.assertEqual(
                window.response_style_combo.currentText(),
                "Balanced",
            )
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
