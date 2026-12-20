"""Desktop interface for selecting devices and testing audio streams."""

from __future__ import annotations

from pathlib import Path
from time import monotonic

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QCloseEvent,
    QFont,
    QGuiApplication,
    QPalette,
    QTextBlockFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ai.assistant import AssistantReply, AssistantService
from ai.speech import GeminiSpeechService
from audio.devices import AudioDevice, AudioDevices
from audio.manager import AudioManager
from audio.transcription import (
    TranscriptSegment,
    TranscriptionService,
    detect_transcript_language,
)
from audio.wake_word import VoiceInteractionState, WakeWordService
from config import (
    DEFAULT_GEMINI_TTS_VOICE,
    DEFAULT_LANGUAGE,
    DEFAULT_QUESTION_SILENCE_TIMEOUT_SECONDS,
    DEFAULT_RESPONSE_STYLE,
    GEMINI_TTS_VOICES,
    LANGUAGES,
    RESPONSE_STYLES,
)
from diagnostics.performance import PerformanceDiagnostics
from interface.settings import (
    ApplicationSettings,
    load_application_settings,
    load_pdf_context_enabled,
    save_application_settings,
    save_pdf_context_enabled,
)
from knowledge.indexer import DocumentInfo, VisionIndexPlan, VisionProgress
from knowledge.manager import DocumentLibrary
from knowledge.search import SearchMatch
from knowledge.vision import VISION_MODEL
from networking.gemini_proxy import (
    ProxyConfigurationError,
    Socks5ProxySettings,
    load_socks5_settings,
    save_socks5_settings,
)
DOCUMENTS_DIRECTORY = Path(__file__).resolve().parents[1] / "documents"
SPEECH_PLAYBACK_MIN_WATCHDOG_SECONDS = 5.0
SPEECH_PLAYBACK_DRAIN_GRACE_SECONDS = 1.0


def _apply_light_palette() -> None:
    application = QApplication.instance()
    if not isinstance(application, QApplication):
        return

    application.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#f8fafc"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#101828"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#f2f4f7"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#101828"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#101828"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#175cd3"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#101828"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#667085"))
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.WindowText,
        QColor("#667085"),
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.Text,
        QColor("#667085"),
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.ButtonText,
        QColor("#667085"),
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled,
        QPalette.ColorRole.Button,
        QColor("#f2f4f7"),
    )
    application.setPalette(palette)


class MainWindow(QMainWindow):
    """Main window with live device discovery, capture, and playback tests."""

    def __init__(self) -> None:
        super().__init__()
        application_settings = load_application_settings()
        self.performance_diagnostics = PerformanceDiagnostics()
        _apply_light_palette()
        self.setWindowTitle("ClassroomAI")
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1_000, 800)
        else:
            available = screen.availableGeometry()
            self.resize(
                min(1_050, max(640, available.width() - 40)),
                min(900, max(480, available.height() - 80)),
            )
        self.setMinimumSize(600, 480)
        self.setFont(QFont("Segoe UI", 10))
        self._listening_requested = False
        self._capture_active = False
        self._playback_active = False
        self._sample_rate = 0
        self._device_scan_completed = False
        self._startup_scan_attempts = 0
        self._pending_transcription_start = False
        self._transcription_error = False
        self._wake_word_enabled = False
        self._wake_audio_subscription = None
        self._transcription_stream_active = False
        self._voice_interaction_enabled = False
        self._voice_turn_active = False
        self._active_voice_turn_id: int | None = None
        self._latest_voice_turn_id = -1
        self._active_speech_generation: int | None = None
        self._voice_speaking = False
        self._speech_generation_finished = False
        self._speech_playback_seen = False
        self._speech_playback_completed = False
        self._speech_audio_duration_seconds = 0.0
        self._voice_resume_transcription = False
        self._speech_completion_deadline = 0.0
        self._speech_turn_started_at: float | None = None
        self._tts_first_playback_recorded = False
        self._active_assistant_generation: int | None = None
        self._active_assistant_request_id: int | None = None
        self._assistant_stream_start: int | None = None
        self._assistant_stream_end: int | None = None
        self._voice_state = VoiceInteractionState.IDLE
        self._last_ui_update_count = 0
        self._last_ui_sample_at = monotonic()

        self.input_device_combo = QComboBox()
        self.input_device_combo.setObjectName("inputDeviceCombo")
        self._configure_device_combo(self.input_device_combo)
        self.input_device_combo.addItem("Finding microphones...")
        self.input_device_combo.setEnabled(False)
        self.output_device_combo = QComboBox()
        self.output_device_combo.setObjectName("outputDeviceCombo")
        self._configure_device_combo(self.output_device_combo)
        self.output_device_combo.addItem("Finding speakers...")
        self.output_device_combo.setEnabled(False)

        self.refresh_button = QPushButton("Refresh devices")
        self.refresh_button.clicked.connect(self.refresh_audio_devices)
        self.listen_button = QPushButton("Start listening")
        self.listen_button.setObjectName("listenButton")
        self.listen_button.setToolTip(
            "Starting sends selected microphone audio to Google's Gemini Live API "
            "for transcription. This app does not save audio to disk."
        )
        self.listen_button.clicked.connect(self._toggle_listening)
        self.test_output_button = QPushButton("Test output tone")
        self.test_output_button.clicked.connect(self._play_test_tone)
        self.stop_playback_button = QPushButton("Stop playback")
        self.stop_playback_button.setEnabled(False)
        self.stop_playback_button.clicked.connect(self._stop_playback)

        self.status_label = QLabel("Stopped")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.device_error_label = QLabel()
        self.device_error_label.setObjectName("deviceErrorLabel")
        self.device_error_label.setWordWrap(True)
        self.device_error_label.setStyleSheet("color: #b42318;")

        self.input_level_bar = self._make_level_bar("Input level")
        self.output_level_bar = self._make_level_bar("Output level")
        self.transcription_status_label = QLabel("Stopped")
        self.transcription_status_label.setObjectName("transcriptionStatusLabel")
        self.transcription_detail_label = QLabel(
            "Start listening to stream microphone audio to Gemini for transcription."
        )
        self.transcription_detail_label.setObjectName("transcriptionDetailLabel")
        self.transcription_detail_label.setWordWrap(True)
        self.transcription_usage_label = QLabel("Gemini usage: —")
        self.transcription_usage_label.setObjectName("transcriptionUsageLabel")
        self.transcription_usage_label.setWordWrap(True)
        self.transcription_usage_label.setToolTip(
            "Approximate paid-tier estimate based on $0.0064 per audio minute. "
            "Actual billing depends on your Google AI plan. Token counts are shown "
            "when the API reports them."
        )
        self.transcription_language_label = QLabel("Detected language: —")
        self.transcription_language_label.setObjectName(
            "transcriptionLanguageLabel"
        )
        self.transcription_view = QPlainTextEdit()
        self.transcription_view.setObjectName("conversationView")
        self.transcription_view.setReadOnly(True)
        self.transcription_view.setPlaceholderText(
            "Lecture transcript, questions, and Gemini responses will appear here."
        )
        self.transcription_view.setMinimumHeight(300)
        self.transcription_view.document().setMaximumBlockCount(2_000)
        self.clear_transcript_button = QPushButton("Clear conversation")
        self.clear_transcript_button.setObjectName("clearConversationButton")
        self.clear_transcript_button.clicked.connect(
            self._clear_conversation
        )
        self.performance_diagnostics_checkbox = QCheckBox(
            "Enable detailed diagnostics"
        )
        self.performance_diagnostics_checkbox.setObjectName(
            "performanceDiagnosticsEnabledCheckbox"
        )
        self.performance_diagnostics_checkbox.setToolTip(
            "Disabling this stops metric collection and periodic diagnostic logging."
        )
        self.performance_diagnostics_checkbox.setChecked(
            application_settings.diagnostics_enabled
        )
        self.performance_diagnostics_checkbox.toggled.connect(
            self._set_performance_diagnostics_enabled
        )
        self.performance_labels = {
            key: QLabel("Collecting…")
            for key in (
                "capture",
                "transcription",
                "gemini",
                "queues",
                "search",
                "drops",
                "resources",
                "ui",
            )
        }
        for key, label in self.performance_labels.items():
            label.setObjectName(f"performance{key.title()}Label")
            label.setWordWrap(True)

        self.document_status_label = QLabel("Loading course documents...")
        self.document_status_label.setObjectName("documentStatusLabel")
        self.document_status_label.setWordWrap(True)
        self.document_progress_bar = QProgressBar()
        self.document_progress_bar.setObjectName("documentProgressBar")
        self.document_progress_bar.setRange(0, 0)
        self.document_progress_bar.setFormat("Preparing PDF analysis…")
        self.document_progress_bar.setVisible(False)
        self.document_list = QListWidget()
        self.document_list.setObjectName("documentList")
        self.document_list.setMinimumHeight(72)
        self.document_list.setMaximumHeight(120)
        self.add_documents_button = QPushButton("Add PDFs")
        self.add_documents_button.clicked.connect(self._add_documents)
        self.remove_document_button = QPushButton("Remove selected")
        self.remove_document_button.clicked.connect(self._remove_selected_document)
        self.refresh_documents_button = QPushButton("Refresh index")
        self.refresh_documents_button.clicked.connect(
            self._refresh_document_index
        )
        self.document_matches_list = QListWidget()
        self.document_matches_list.setObjectName("documentMatchesList")
        self.document_matches_list.setMinimumHeight(72)
        self.document_matches_list.setMaximumHeight(130)
        self.document_matches_list.currentItemChanged.connect(
            self._document_match_selected
        )
        self.document_passage_view = QPlainTextEdit()
        self.document_passage_view.setObjectName("documentPassageView")
        self.document_passage_view.setReadOnly(True)
        self.document_passage_view.setPlaceholderText(
            "Select a match to view the extracted passage and its PDF reference."
        )
        self.document_passage_view.setMinimumHeight(105)
        self.assistant_status_label = QLabel("Ready")
        self.assistant_status_label.setObjectName("assistantStatusLabel")
        self.assistant_conversation_view = self.transcription_view
        self.assistant_question_input = QPlainTextEdit()
        self.assistant_question_input.setObjectName("assistantQuestionInput")
        self.assistant_question_input.setPlaceholderText(
            "Ask a question in English, فارسی, or both…"
        )
        self.assistant_question_input.setMinimumHeight(68)
        self.assistant_question_input.setMaximumHeight(100)
        self.assistant_question_input.textChanged.connect(
            self._assistant_question_changed
        )
        self.assistant_send_button = QPushButton("Ask Gemini")
        self.assistant_send_button.setObjectName("assistantSendButton")
        self.assistant_send_button.setEnabled(False)
        self.assistant_send_button.clicked.connect(self._send_assistant_question)
        self.assistant_clear_button = self.clear_transcript_button
        self.pdf_context_enabled_checkbox = QCheckBox(
            "Use PDF passages in answers"
        )
        self.pdf_context_enabled_checkbox.setObjectName(
            "pdfContextEnabledCheckbox"
        )
        self.pdf_context_enabled_checkbox.setChecked(
            load_pdf_context_enabled()
        )
        self.pdf_context_enabled_checkbox.setToolTip(
            "When enabled, relevant local PDF passages are retrieved and "
            "included in Gemini answers. Disable this to ask Gemini without "
            "PDF context."
        )
        self.pdf_context_enabled_checkbox.toggled.connect(
            self._pdf_context_enabled_changed
        )
        self.wake_word_enabled_checkbox = QCheckBox(
            "Enable voice interaction (local wake phrase)"
        )
        self.wake_word_enabled_checkbox.setObjectName("wakeWordEnabledCheckbox")
        self.wake_word_enabled_checkbox.setChecked(
            application_settings.wake_word_enabled
        )
        self.wake_word_enabled_checkbox.setToolTip(
            "Listens locally for “Gemini, speak”, captures a spoken question, "
            "and generates a spoken answer. Wake detection does not send audio "
            "to Gemini."
        )
        self.wake_word_enabled_checkbox.toggled.connect(
            self._set_wake_word_enabled
        )
        self.wake_word_status_label = QLabel(
            "On. Waiting for a microphone and “Listening locally”."
        )
        self.wake_word_status_label.setObjectName("wakeWordStatusLabel")
        self.wake_word_status_label.setWordWrap(True)
        self.voice_state_label = QLabel("IDLE · Voice interaction off")
        self.voice_state_label.setObjectName("voiceInteractionStateLabel")
        self.voice_state_label.setWordWrap(True)
        self.question_silence_timeout_spinbox = QDoubleSpinBox()
        self.question_silence_timeout_spinbox.setObjectName(
            "questionSilenceTimeoutSpinBox"
        )
        self.question_silence_timeout_spinbox.setRange(0.4, 5.0)
        self.question_silence_timeout_spinbox.setSingleStep(0.2)
        self.question_silence_timeout_spinbox.setDecimals(1)
        self.question_silence_timeout_spinbox.setSuffix(" s")
        self.question_silence_timeout_spinbox.setValue(
            application_settings.question_silence_timeout_seconds
        )
        self.question_silence_timeout_spinbox.valueChanged.connect(
            self._question_silence_timeout_changed
        )
        self.tts_voice_combo = QComboBox()
        self.tts_voice_combo.setObjectName("ttsVoiceCombo")
        self.tts_voice_combo.addItems(GEMINI_TTS_VOICES)
        self.tts_voice_combo.setCurrentText(
            application_settings.tts_voice
            if application_settings.tts_voice in GEMINI_TTS_VOICES
            else DEFAULT_GEMINI_TTS_VOICE
        )
        self.tts_speed_spinbox = QDoubleSpinBox()
        self.tts_speed_spinbox.setObjectName("ttsSpeedSpinBox")
        self.tts_speed_spinbox.setRange(0.75, 1.5)
        self.tts_speed_spinbox.setSingleStep(0.05)
        self.tts_speed_spinbox.setDecimals(2)
        self.tts_speed_spinbox.setSuffix("×")
        self.tts_speed_spinbox.setValue(application_settings.tts_speed)
        self.tts_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.tts_volume_slider.setObjectName("ttsVolumeSlider")
        self.tts_volume_slider.setRange(0, 100)
        self.tts_volume_slider.setValue(application_settings.tts_volume)
        self.tts_volume_slider.setToolTip("Spoken answer output volume")
        self.tts_usage_label = QLabel("Speech usage: —")
        self.tts_usage_label.setObjectName("ttsUsageLabel")
        self.tts_usage_label.setWordWrap(True)
        self.wake_word_activation_label = QLabel("Assistant not activated")
        self.wake_word_activation_label.setObjectName("wakeWordActivationLabel")
        self.voice_stop_button = QPushButton("Stop speaking / interrupt")
        self.voice_stop_button.setObjectName("voiceStopButton")
        self.voice_stop_button.setEnabled(False)
        self.voice_stop_button.clicked.connect(self._stop_voice_response)
        self.voice_interruption_checkbox = QCheckBox(
            "Allow manual interruption"
        )
        self.voice_interruption_checkbox.setObjectName(
            "voiceInterruptionCheckbox"
        )
        self.voice_interruption_checkbox.setChecked(
            application_settings.voice_interruption_enabled
        )
        self.voice_interruption_checkbox.toggled.connect(
            self._voice_interruption_changed
        )
        self.manual_activation_button = QPushButton("Activate assistant")
        self.manual_activation_button.setObjectName("manualActivationButton")
        self.manual_activation_button.clicked.connect(
            self._manual_assistant_activation
        )
        self._activation_reset_timer = QTimer(self)
        self._activation_reset_timer.setSingleShot(True)
        self._activation_reset_timer.setInterval(5_000)
        self._activation_reset_timer.timeout.connect(
            self._reset_assistant_activation
        )
        self._speech_completion_timer = QTimer(self)
        self._speech_completion_timer.setInterval(100)
        self._speech_completion_timer.timeout.connect(
            self._check_speech_playback_completion
        )
        self.document_search_timer = QTimer(self)
        self.document_search_timer.setSingleShot(True)
        self.document_search_timer.setInterval(850)
        self.document_search_timer.timeout.connect(self._search_lecture_context)
        self.performance_refresh_timer = QTimer(self)
        self.performance_refresh_timer.setInterval(1_000)
        self.performance_refresh_timer.timeout.connect(
            self._refresh_performance_panel
        )
        self.performance_refresh_timer.start()

        self.language_combo = QComboBox()
        self.language_combo.addItems(LANGUAGES)
        self.language_combo.setCurrentText(
            application_settings.language
            if application_settings.language in LANGUAGES
            else DEFAULT_LANGUAGE
        )
        self.language_combo.setObjectName("languageCombo")

        self.response_style_combo = QComboBox()
        self.response_style_combo.addItems(RESPONSE_STYLES)
        self.response_style_combo.setCurrentText(
            application_settings.response_style
            if application_settings.response_style in RESPONSE_STYLES
            else DEFAULT_RESPONSE_STYLE
        )
        self.response_style_combo.setObjectName("responseStyleCombo")

        proxy_settings = load_socks5_settings()
        self.socks5_proxy_checkbox = QCheckBox(
            "Route Gemini API traffic through a SOCKS5 proxy"
        )
        self.socks5_proxy_checkbox.setObjectName("socks5ProxyEnabledCheckbox")
        self.socks5_proxy_checkbox.setChecked(proxy_settings.enabled)
        self.socks5_proxy_host_input = QLineEdit(proxy_settings.host)
        self.socks5_proxy_host_input.setObjectName("socks5ProxyHostInput")
        self.socks5_proxy_host_input.setPlaceholderText("Proxy host or IP address")
        self.socks5_proxy_port_input = QSpinBox()
        self.socks5_proxy_port_input.setObjectName("socks5ProxyPortInput")
        self.socks5_proxy_port_input.setRange(1, 65_535)
        self.socks5_proxy_port_input.setValue(proxy_settings.port)
        self.socks5_proxy_username_input = QLineEdit(proxy_settings.username)
        self.socks5_proxy_username_input.setObjectName("socks5ProxyUsernameInput")
        self.socks5_proxy_username_input.setPlaceholderText("Optional")
        self.socks5_proxy_password_input = QLineEdit()
        self.socks5_proxy_password_input.setObjectName("socks5ProxyPasswordInput")
        self.socks5_proxy_password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.socks5_proxy_password_input.setPlaceholderText(
            "Stored securely; leave blank to keep"
        )
        self.socks5_proxy_status_label = QLabel(
            "SOCKS5 proxy is enabled." if proxy_settings.enabled
            else "SOCKS5 proxy is disabled; Gemini API traffic connects directly."
        )
        self.socks5_proxy_status_label.setObjectName("socks5ProxyStatusLabel")
        self.socks5_proxy_status_label.setWordWrap(True)
        self.save_proxy_settings_button = QPushButton("Save proxy settings")
        self.save_proxy_settings_button.setObjectName("saveProxySettingsButton")
        self.save_proxy_settings_button.clicked.connect(self._save_proxy_settings)

        self._build_layout()
        self._saved_input_device_index = (
            application_settings.input_device_index
        )
        self._saved_output_device_index = (
            application_settings.output_device_index
        )
        self.input_device_combo.currentIndexChanged.connect(
            self._input_device_selected
        )
        self.output_device_combo.currentIndexChanged.connect(
            self._output_device_selected
        )

        self.audio_manager = AudioManager(self.performance_diagnostics)
        self.audio_manager.devices_ready.connect(self._devices_ready)
        self.audio_manager.capture_state_changed.connect(self._capture_state_changed)
        self.audio_manager.playback_state_changed.connect(self._playback_state_changed)
        self.audio_manager.playback_finished.connect(
            self._speech_playback_finished
        )
        self.audio_manager.input_level_changed.connect(
            lambda level: self._update_level(self.input_level_bar, level)
        )
        self.audio_manager.output_level_changed.connect(
            lambda level: self._update_level(self.output_level_bar, level)
        )
        self.audio_manager.error_occurred.connect(self._show_audio_error)
        self.audio_manager.input_selection_rejected.connect(
            self._restore_input_selection
        )
        self.audio_manager.output_selection_rejected.connect(
            self._restore_output_selection
        )
        self.wake_word_service = WakeWordService(
            silence_timeout_seconds=self.question_silence_timeout_spinbox.value()
        )
        self.wake_word_service.status_changed.connect(
            self._wake_word_status_changed
        )
        self.wake_word_service.wake_word_detected.connect(
            self._wake_word_detected
        )
        self.wake_word_service.question_listening_started.connect(
            self._voice_question_started
        )
        self.wake_word_service.question_ready.connect(
            self._voice_question_ready
        )
        self.wake_word_service.question_capture_failed.connect(
            self._voice_question_capture_failed
        )
        self.wake_word_service.error_occurred.connect(
            self._wake_word_failed
        )
        self.transcription_service = TranscriptionService(
            self.audio_manager,
            diagnostics=self.performance_diagnostics,
        )
        self.transcription_service.status_changed.connect(
            self._transcription_status_changed
        )
        self.transcription_service.language_changed.connect(
            self._transcription_language_changed
        )
        self.transcription_service.segment_ready.connect(
            self._transcription_segment_ready
        )
        self.transcription_service.model_ready.connect(
            self._transcription_model_ready
        )
        self.transcription_service.error_occurred.connect(
            self._transcription_failed
        )
        self.transcription_service.usage_changed.connect(
            self._transcription_usage_changed
        )
        self.transcription_service.question_transcribed.connect(
            self._voice_question_transcribed
        )
        self.transcription_service.question_error.connect(
            self._voice_question_failed
        )
        self.document_library = DocumentLibrary(
            DOCUMENTS_DIRECTORY,
            diagnostics=self.performance_diagnostics,
        )
        self.document_library.documents_changed.connect(
            self._documents_changed
        )
        self.document_library.matches_changed.connect(
            self._document_matches_changed
        )
        self.document_library.status_changed.connect(
            self._document_status_changed
        )
        self.document_library.progress_changed.connect(
            self._document_progress_changed
        )
        self.document_library.error_occurred.connect(
            self._document_operation_failed
        )
        self.document_library.vision_confirmation_requested.connect(
            self._confirm_vision_indexing
        )
        self.document_library.vision_confirmation_pending.connect(
            self._vision_confirmation_pending_changed
        )
        self.assistant_service = AssistantService(
            self.document_library.search_for_assistant,
            diagnostics=self.performance_diagnostics,
        )
        self.assistant_service.pending_changed.connect(
            self._assistant_pending_changed
        )
        self.assistant_service.answer_stream_started.connect(
            self._assistant_stream_started
        )
        self.assistant_service.answer_chunk_ready.connect(
            self._assistant_answer_chunk_ready
        )
        self.assistant_service.answer_sentence_ready.connect(
            self._assistant_answer_sentence_ready
        )
        self.assistant_service.answer_ready.connect(self._assistant_answer_ready)
        self.assistant_service.error_occurred.connect(self._assistant_error)
        self.assistant_service.request_error.connect(
            self._voice_assistant_failed
        )
        self.assistant_service.conversation_cleared.connect(
            self._assistant_conversation_cleared
        )
        self.speech_service = GeminiSpeechService(
            diagnostics=self.performance_diagnostics
        )
        self.speech_service.status_changed.connect(self._speech_status_changed)
        self.speech_service.audio_chunk_ready.connect(
            self._speech_audio_chunk_ready
        )
        self.speech_service.speech_completed.connect(
            self._speech_generation_completed
        )
        self.speech_service.speech_turn_completed.connect(
            self._speech_turn_completed
        )
        self.speech_service.usage_changed.connect(
            self.tts_usage_label.setText
        )
        self.speech_service.error_occurred.connect(self._speech_failed)
        self.document_library.scan_documents()
        self._startup_retry_timer = QTimer(self)
        self._startup_retry_timer.setInterval(350)
        self._startup_retry_timer.timeout.connect(self._retry_startup_device_scan)
        self._startup_retry_timer.start()
        self._wake_recovery_timer = QTimer(self)
        self._wake_recovery_timer.setInterval(3_000)
        self._wake_recovery_timer.timeout.connect(self._retry_wake_word_capture)
        QTimer.singleShot(100, self.refresh_audio_devices)

    @staticmethod
    def _make_level_bar(label: str) -> QProgressBar:
        progress = QProgressBar()
        progress.setObjectName(label.replace(" ", "") + "Bar")
        progress.setRange(0, 1_000)
        progress.setValue(0)
        progress.setFormat(f"{label}: %p%")
        progress.setTextVisible(True)
        return progress

    @staticmethod
    def _configure_device_combo(combo: QComboBox) -> None:
        combo.setMinimumHeight(40)
        combo.setMinimumContentsLength(36)
        combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )

    @staticmethod
    def _make_collapsible_section(
        title: str,
        content: QWidget,
        object_name: str,
        *,
        expanded: bool = False,
    ) -> QWidget:
        section = QWidget()
        section.setObjectName(f"{object_name}Section")
        section_layout = QVBoxLayout(section)
        section_layout.setContentsMargins(0, 0, 0, 0)
        section_layout.setSpacing(4)

        toggle = QToolButton()
        toggle.setObjectName(f"{object_name}Toggle")
        toggle.setText(title)
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        toggle.setStyleSheet(
            "QToolButton { text-align: left; color: #101828; "
            "font-size: 11pt; font-weight: 600; background: #ffffff; "
            "border: 1px solid #d0d5dd; border-radius: 8px; "
            "padding: 10px 12px; }"
            "QToolButton:hover { background: #eff6ff; border-color: #175cd3; }"
        )

        if isinstance(content, QGroupBox):
            content.setTitle("")
        content.setObjectName(f"{object_name}Content")
        content.setVisible(expanded)

        def set_expanded(checked: bool) -> None:
            toggle.setArrowType(
                Qt.ArrowType.DownArrow
                if checked
                else Qt.ArrowType.RightArrow
            )
            content.setVisible(checked)

        toggle.toggled.connect(set_expanded)
        set_expanded(expanded)
        section_layout.addWidget(toggle)
        section_layout.addWidget(content)
        return section

    def _build_layout(self) -> None:
        central_widget = QWidget()
        central_widget.setObjectName("mainContainer")
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        scroll_area = QScrollArea()
        scroll_area.setObjectName("contentScrollArea")
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        content_widget = QWidget()
        content_widget.setObjectName("contentSurface")
        root_layout = QVBoxLayout(content_widget)
        root_layout.setContentsMargins(24, 20, 24, 20)
        root_layout.setSpacing(12)

        title = QLabel("ClassroomAI")
        title.setStyleSheet(
            "font-size: 26px; font-weight: 700; color: #101828;"
        )
        subtitle = QLabel("Audio setup and device testing")
        subtitle.setStyleSheet("font-size: 11pt; color: #475467;")

        header_layout = QHBoxLayout()
        header_layout.setSpacing(14)
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)

        audio_group = QGroupBox("Microphone and speaker")
        audio_group.setObjectName("audioSettingsGroup")
        audio_form = QFormLayout(audio_group)
        audio_form.setSpacing(10)
        audio_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        audio_form.addRow("Microphone (input)", self.input_device_combo)
        audio_form.addRow("Microphone level", self.input_level_bar)
        audio_form.addRow("Speaker or headphones (output)", self.output_device_combo)
        audio_form.addRow("Output level", self.output_level_bar)

        device_actions = QHBoxLayout()
        device_actions.setSpacing(10)
        device_actions.addWidget(self.refresh_button)
        device_actions.addStretch()
        audio_form.addRow("", device_actions)
        playback_actions = QHBoxLayout()
        playback_actions.setSpacing(10)
        playback_actions.addWidget(self.test_output_button)
        playback_actions.addWidget(self.stop_playback_button)
        audio_form.addRow("", playback_actions)
        audio_form.addRow("", self.device_error_label)

        settings_group = QGroupBox("Assistant preferences")
        settings_group.setObjectName("assistantPreferencesSettingsGroup")
        settings_form = QFormLayout(settings_group)
        settings_form.setSpacing(10)
        settings_form.addRow("Language", self.language_combo)
        settings_form.addRow("Response style", self.response_style_combo)
        settings_form.addRow(
            "PDF context",
            self.pdf_context_enabled_checkbox,
        )
        settings_form.addRow("", self.socks5_proxy_checkbox)
        settings_form.addRow("SOCKS5 host", self.socks5_proxy_host_input)
        settings_form.addRow("SOCKS5 port", self.socks5_proxy_port_input)
        settings_form.addRow("Proxy username", self.socks5_proxy_username_input)
        settings_form.addRow("Proxy password", self.socks5_proxy_password_input)
        settings_form.addRow("", self.save_proxy_settings_button)
        settings_form.addRow("", self.socks5_proxy_status_label)

        performance_group = QGroupBox("Performance diagnostics")
        performance_group.setObjectName("performanceSettingsGroup")
        performance_layout = QVBoxLayout(performance_group)
        performance_layout.addWidget(self.performance_diagnostics_checkbox)
        performance_grid = QGridLayout()
        performance_grid.addWidget(QLabel("Capture"), 0, 0)
        performance_grid.addWidget(self.performance_labels["capture"], 0, 1)
        performance_grid.addWidget(QLabel("Transcription"), 1, 0)
        performance_grid.addWidget(self.performance_labels["transcription"], 1, 1)
        performance_grid.addWidget(QLabel("Gemini request"), 2, 0)
        performance_grid.addWidget(self.performance_labels["gemini"], 2, 1)
        performance_grid.addWidget(QLabel("Audio queues"), 3, 0)
        performance_grid.addWidget(self.performance_labels["queues"], 3, 1)
        performance_grid.addWidget(QLabel("Document search / task queue"), 4, 0)
        performance_grid.addWidget(self.performance_labels["search"], 4, 1)
        performance_grid.addWidget(QLabel("Dropped chunks / failures"), 5, 0)
        performance_grid.addWidget(self.performance_labels["drops"], 5, 1)
        performance_grid.addWidget(QLabel("CPU / memory / workers"), 6, 0)
        performance_grid.addWidget(self.performance_labels["resources"], 6, 1)
        performance_grid.addWidget(QLabel("UI responsiveness"), 7, 0)
        performance_grid.addWidget(self.performance_labels["ui"], 7, 1)
        performance_layout.addLayout(performance_grid)
        self.performance_log_path_label = QLabel(
            f"Periodic, content-free summaries: {self.performance_diagnostics.log_path}"
        )
        self.performance_log_path_label.setWordWrap(True)
        self.performance_log_path_label.setObjectName("performanceLogPathLabel")
        performance_layout.addWidget(self.performance_log_path_label)

        documents_group = QGroupBox("Course documents and lecture matches")
        documents_group.setObjectName("documentSettingsGroup")
        documents_layout = QVBoxLayout(documents_group)
        documents_layout.setSpacing(8)
        documents_layout.addWidget(self.document_status_label)
        documents_layout.addWidget(self.document_progress_bar)
        documents_layout.addWidget(self.document_list)
        document_actions = QHBoxLayout()
        document_actions.addWidget(self.add_documents_button)
        document_actions.addWidget(self.remove_document_button)
        document_actions.addWidget(self.refresh_documents_button)
        documents_layout.addLayout(document_actions)
        documents_layout.addWidget(QLabel("Relevant passages"))
        documents_layout.addWidget(self.document_matches_list)
        documents_layout.addWidget(self.document_passage_view)

        wake_word_group = QGroupBox("Local wake word")
        wake_word_group.setObjectName("wakeWordSettingsGroup")
        wake_word_layout = QVBoxLayout(wake_word_group)
        wake_word_layout.setSpacing(8)
        wake_word_layout.addWidget(self.wake_word_enabled_checkbox)
        wake_word_layout.addWidget(self.wake_word_status_label)
        wake_word_layout.addWidget(self.voice_state_label)
        voice_settings = QFormLayout()
        voice_settings.addRow(
            "Question end silence",
            self.question_silence_timeout_spinbox,
        )
        voice_settings.addRow("Speech voice", self.tts_voice_combo)
        voice_settings.addRow("Speaking speed", self.tts_speed_spinbox)
        voice_settings.addRow("Speaking volume", self.tts_volume_slider)
        wake_word_layout.addLayout(voice_settings)
        wake_word_layout.addWidget(self.tts_usage_label)
        activation_row = QHBoxLayout()
        activation_row.addWidget(self.wake_word_activation_label)
        activation_row.addStretch()
        activation_row.addWidget(self.voice_interruption_checkbox)
        activation_row.addWidget(self.voice_stop_button)
        activation_row.addWidget(self.manual_activation_button)
        wake_word_layout.addLayout(activation_row)
        wake_word_note = QLabel(
            "Wake detection and question silence detection are local. Only the "
            "captured question is sent to Gemini transcription; the answer is "
            "sent to Gemini speech generation. While Gemini speaks, microphone "
            "capture is stopped to prevent feedback."
        )
        wake_word_note.setWordWrap(True)
        wake_word_note.setStyleSheet("color: #475467; font-size: 9pt;")
        wake_word_layout.addWidget(wake_word_note)

        conversation_group = QGroupBox("Lecture and Gemini conversation")
        conversation_group.setObjectName("conversationGroup")
        conversation_layout = QVBoxLayout(conversation_group)
        conversation_layout.setSpacing(8)
        conversation_header = QHBoxLayout()
        conversation_header.addWidget(self.transcription_status_label)
        conversation_header.addWidget(self.transcription_language_label)
        conversation_header.addStretch()
        conversation_header.addWidget(self.clear_transcript_button)
        conversation_layout.addLayout(conversation_header)
        conversation_layout.addWidget(self.transcription_detail_label)
        conversation_layout.addWidget(self.transcription_usage_label)
        conversation_layout.addWidget(self.transcription_view, 1)
        conversation_actions = QHBoxLayout()
        question_column = QVBoxLayout()
        question_column.setSpacing(4)
        question_column.addWidget(self.assistant_question_input, 1)
        question_column.addWidget(self.assistant_status_label)
        conversation_actions.addLayout(question_column, 1)
        conversation_actions.addWidget(self.assistant_send_button)
        conversation_layout.addLayout(conversation_actions)

        settings_container = QGroupBox("Settings")
        settings_container.setObjectName("settingsContainer")
        settings_layout = QVBoxLayout(settings_container)
        settings_layout.setSpacing(10)
        settings_layout.addWidget(audio_group)
        settings_layout.addWidget(wake_word_group)
        settings_layout.addWidget(documents_group)
        settings_layout.addWidget(settings_group)
        settings_layout.addWidget(performance_group)

        phase_note = QLabel(
            "Microphone audio is streamed to Google's Gemini Live API for "
            "transcription. When you ask Gemini a question, recent transcript "
            "segments are sent. Relevant local PDF passages are also sent when "
            "PDF context is enabled. "
            "ClassroomAI does not save audio to disk."
        )
        phase_note.setWordWrap(True)
        phase_note.setStyleSheet(
            "color: #344054; background: #f2f4f7; "
            "border: 1px solid #d0d5dd; border-radius: 8px; padding: 14px;"
        )

        root_layout.addLayout(header_layout)
        root_layout.addWidget(subtitle)
        root_layout.addWidget(
            self._make_collapsible_section(
                "Lecture and Gemini conversation",
                conversation_group,
                "conversation",
                expanded=True,
            ),
            1,
        )
        root_layout.addWidget(
            self._make_collapsible_section(
                "Settings",
                settings_container,
                "settings",
            )
        )
        root_layout.addWidget(phase_note)
        root_layout.addStretch()

        scroll_area.setWidget(content_widget)
        main_layout.addWidget(scroll_area, 1)
        main_layout.addWidget(self.listen_button)
        self.setCentralWidget(central_widget)
        self.setStyleSheet(
            "QMainWindow, QWidget#mainContainer, QWidget#contentSurface, "
            "QScrollArea, QScrollArea QWidget#qt_scrollarea_viewport { "
            "background-color: #f8fafc; }"
            "QScrollArea { border: none; }"
            "QGroupBox { color: #101828; font-size: 11pt; font-weight: 600; "
            "background: #ffffff; border: 1px solid #d0d5dd; border-radius: 10px; "
            "margin-top: 12px; padding: 12px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 6px; }"
            "QLabel { color: #344054; }"
            "#transcriptionStatusLabel { font-weight: 600; }"
            "#transcriptionDetailLabel { color: #475467; font-size: 9pt; }"
            "#transcriptionUsageLabel { color: #475467; font-size: 8pt; }"
            "#documentStatusLabel { color: #475467; font-size: 9pt; }"
            "#assistantStatusLabel { color: #475467; font-size: 9pt; }"
            "QComboBox, QPushButton { min-height: 38px; padding: 0 12px; "
            "font-size: 10pt; }"
            "QComboBox { color: #101828; background: #ffffff; "
            "border: 1px solid #98a2b3; border-radius: 6px; }"
            "QComboBox:hover { border-color: #175cd3; }"
            "QComboBox::drop-down { width: 28px; border-left: 1px solid #d0d5dd; }"
            "QComboBox QAbstractItemView { color: #101828; background: #ffffff; "
            "selection-background-color: #dbeafe; selection-color: #101828; }"
            "QProgressBar { min-height: 24px; color: #101828; text-align: center; "
            "background: #ffffff; border: 1px solid #98a2b3; border-radius: 5px; }"
            "QProgressBar::chunk { background: #12b76a; border-radius: 4px; }"
            "QPlainTextEdit { color: #101828; background: #ffffff; "
            "border: 1px solid #98a2b3; border-radius: 6px; padding: 8px; "
            "font-size: 10pt; selection-background-color: #175cd3; "
            "selection-color: #ffffff; }"
            "QPushButton { color: #101828; border: 1px solid #98a2b3; "
            "border-radius: 6px; background: #ffffff; }"
            "QPushButton:hover { background: #eff6ff; border-color: #175cd3; }"
            "QPushButton:disabled { color: #667085; background: #f2f4f7; }"
            "#listenButton { color: #ffffff; background: #175cd3; "
            "border-color: #175cd3; font-weight: 600; }"
            "#listenButton:hover { background: #1849a9; }"
            "QScrollBar:vertical { width: 12px; background: #f2f4f7; "
            "margin: 2px; border-radius: 6px; }"
            "QScrollBar::handle:vertical { min-height: 28px; "
            "background: #98a2b3; border-radius: 5px; }"
            "QScrollBar::handle:vertical:hover { background: #667085; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { "
            "height: 0; }"
            "QToolTip { color: #ffffff; background: #101828; "
            "border: 1px solid #344054; padding: 4px; }"
        )

    def refresh_audio_devices(self) -> None:
        """Request a background refresh without blocking the interface."""
        self.device_error_label.clear()
        self.refresh_button.setEnabled(False)
        self.audio_manager.refresh_devices()

    def _retry_startup_device_scan(self) -> None:
        if self._device_scan_completed:
            self._startup_retry_timer.stop()
            return
        self._startup_scan_attempts += 1
        if self._startup_scan_attempts >= 6:
            self._startup_retry_timer.stop()
            self.refresh_button.setEnabled(True)
            self.device_error_label.setText(
                "Device discovery is not responding. Click Refresh devices to retry."
            )
            return
        self.refresh_audio_devices()

    def _devices_ready(self, devices: AudioDevices) -> None:
        self._device_scan_completed = True
        self._startup_retry_timer.stop()
        old_input = self.input_device_combo.currentData()
        old_output = self.output_device_combo.currentData()
        input_index = self._preferred_device(
            old_input
            if isinstance(old_input, int)
            else self._saved_input_device_index,
            devices.default_input,
            devices.inputs,
        )
        output_index = self._preferred_device(
            old_output
            if isinstance(old_output, int)
            else self._saved_output_device_index,
            devices.default_output,
            devices.outputs,
        )

        self._populate_combo(
            self.input_device_combo,
            devices.inputs,
            input_index,
            "No input devices found",
        )
        self._populate_combo(
            self.output_device_combo,
            devices.outputs,
            output_index,
            "No output devices found",
        )
        self.refresh_button.setEnabled(True)
        self.listen_button.setEnabled(input_index is not None)
        self.test_output_button.setEnabled(output_index is not None)
        self.audio_manager.select_input_device(input_index)
        self.audio_manager.select_output_device(output_index)

        if devices.inputs or devices.outputs:
            self.device_error_label.clear()
        elif not self.device_error_label.text():
            self.device_error_label.setText("No audio devices are currently available.")
        if (
            self._wake_word_enabled
            and input_index is not None
            and not self._capture_active
            and not self._playback_active
        ):
            self.audio_manager.start_capture()
        elif (
            self.wake_word_enabled_checkbox.isChecked()
            and input_index is not None
            and not self._wake_word_enabled
        ):
            self._set_wake_word_enabled(True)
        elif (
            self.wake_word_enabled_checkbox.isChecked()
            and input_index is None
        ):
            self.wake_word_enabled_checkbox.setChecked(False)

    @staticmethod
    def _preferred_device(
        current_index: object,
        default_index: int | None,
        available: tuple[AudioDevice, ...],
    ) -> int | None:
        available_indices = {device.index for device in available}
        if isinstance(current_index, int) and current_index in available_indices:
            return current_index
        if default_index in available_indices:
            return default_index
        return available[0].index if available else None

    def _populate_combo(
        self,
        combo: QComboBox,
        devices: tuple[AudioDevice, ...],
        selected_index: int | None,
        empty_text: str,
    ) -> None:
        combo.blockSignals(True)
        combo.clear()
        if devices:
            for device in devices:
                combo.addItem(device.label, device.index)
                combo.setItemData(
                    combo.count() - 1,
                    device.label,
                    Qt.ItemDataRole.ToolTipRole,
                )
            if selected_index is not None:
                combo.setCurrentIndex(combo.findData(selected_index))
                combo.setToolTip(combo.currentText())
            combo.setEnabled(True)
        else:
            combo.addItem(empty_text, None)
            combo.setEnabled(False)
        combo.blockSignals(False)

    def _input_device_selected(self, _: int) -> None:
        self.audio_manager.select_input_device(self.input_device_combo.currentData())

    def _output_device_selected(self, _: int) -> None:
        self.audio_manager.select_output_device(self.output_device_combo.currentData())

    def _restore_input_selection(self, device_index: object) -> None:
        self._restore_combo_selection(self.input_device_combo, device_index)

    def _restore_output_selection(self, device_index: object) -> None:
        self._restore_combo_selection(self.output_device_combo, device_index)

    @staticmethod
    def _restore_combo_selection(combo: QComboBox, device_index: object) -> None:
        combo.blockSignals(True)
        combo.setCurrentIndex(combo.findData(device_index))
        combo.blockSignals(False)

    def _toggle_listening(self) -> None:
        if self._pending_transcription_start:
            self._pending_transcription_start = False
            self.transcription_service.stop_capture()
            self.listen_button.setText("Start listening")
            self._set_transcription_status("Stopped", "Startup cancelled.")
        elif self._listening_requested:
            self._pending_transcription_start = False
            self._listening_requested = False
            if not self._wake_word_enabled:
                self.audio_manager.stop_capture()
            self.transcription_service.stop_capture()
            self.listen_button.setText("Start listening")
            self.listen_button.setEnabled(
                self.input_device_combo.currentData() is not None
            )
            self._update_status()
        else:
            if self.input_device_combo.currentData() is None:
                self._show_audio_error("Select an available microphone first.")
                return
            self._transcription_error = False
            self._pending_transcription_start = True
            self.listen_button.setText("Cancel startup")
            self.listen_button.setEnabled(True)
            self.transcription_service.prepare()

    def _play_test_tone(self) -> None:
        self.test_output_button.setEnabled(False)
        self.audio_manager.select_output_device(
            self.output_device_combo.currentData()
        )
        self.audio_manager.play_test_tone()

    def _stop_playback(self) -> None:
        self.audio_manager.stop_playback()

    def _capture_state_changed(
        self,
        active: bool,
        sample_rate: int,
        requested: bool,
    ) -> None:
        self._capture_active = active
        self._sample_rate = sample_rate
        self.wake_word_service.set_capture_state(active, sample_rate)
        if active:
            self._wake_recovery_timer.stop()
        elif self._wake_word_enabled:
            self._wake_recovery_timer.start()
        if not active and not requested and self._listening_requested:
            self._listening_requested = False
        self.listen_button.setText(
            "Stop listening"
            if self._listening_requested
            else (
                "Cancel startup"
                if self._pending_transcription_start
                else "Start listening"
            )
        )
        self.listen_button.setEnabled(
            self._listening_requested
            or self._pending_transcription_start
            or self.input_device_combo.currentData() is not None
        )
        if not active:
            self.input_level_bar.setValue(0)
            if self._transcription_stream_active:
                self.transcription_service.pause_capture()
                self._transcription_stream_active = False
            elif not self._transcription_error and not self._pending_transcription_start:
                self.transcription_service.stop_capture()
        elif self._listening_requested and not self._transcription_stream_active:
            self._transcription_error = False
            self.transcription_service.start_capture(sample_rate)
            self._transcription_stream_active = True
        elif not self._pending_transcription_start:
            if self._transcription_stream_active:
                self.transcription_service.stop_capture()
                self._transcription_stream_active = False
        self._update_status()

    def _transcription_model_ready(self) -> None:
        if not self._pending_transcription_start:
            return
        self._pending_transcription_start = False
        self._listening_requested = True
        self.listen_button.setText("Stop listening")
        self.listen_button.setEnabled(True)
        self.audio_manager.select_input_device(
            self.input_device_combo.currentData()
        )
        self.audio_manager.start_capture()

    def _set_wake_word_enabled(self, enabled: bool) -> None:
        if enabled:
            if self._wake_word_enabled:
                return
            if self.input_device_combo.currentData() is None:
                self.wake_word_enabled_checkbox.setChecked(False)
                self._show_audio_error(
                    "Select an available microphone before enabling voice interaction."
                )
                return
            self._wake_word_enabled = True
            self._voice_interaction_enabled = True
            self._wake_recovery_timer.start()
            self._wake_audio_subscription = (
                self.audio_manager.subscribe_capture_chunks()
            )
            self.wake_word_service.enable(self._wake_audio_subscription)
            self.audio_manager.select_input_device(
                self.input_device_combo.currentData()
            )
            self.audio_manager.start_capture()
            self._set_voice_state(
                VoiceInteractionState.WAKE_WORD_LISTENING,
                "Loading the local wake-word detector...",
            )
            return

        self._wake_word_enabled = False
        self._voice_interaction_enabled = False
        self._wake_recovery_timer.stop()
        self.wake_word_service.disable()
        self.wake_word_service.set_capture_state(False)
        self._voice_turn_active = False
        self._active_voice_turn_id = None
        self._active_speech_generation = None
        self._voice_speaking = False
        self._voice_resume_transcription = False
        self._speech_completion_timer.stop()
        self.transcription_service.cancel_question_transcription()
        self.assistant_service.cancel_pending()
        self.speech_service.cancel()
        self.audio_manager.stop_playback()
        if self._wake_audio_subscription is not None:
            self.audio_manager.unsubscribe_capture_chunks(
                self._wake_audio_subscription
            )
            self._wake_audio_subscription = None
        if not self._listening_requested:
            self.audio_manager.stop_capture()
        self._wake_word_status_changed(
            "Off. Enable voice interaction to use the wake phrase."
        )
        self._set_voice_state(
            VoiceInteractionState.IDLE,
            "Voice interaction is off.",
        )
        self._update_status()

    def _question_silence_timeout_changed(self, seconds: float) -> None:
        self.wake_word_service.set_silence_timeout(seconds)

    def _pdf_context_enabled_changed(self, enabled: bool) -> None:
        try:
            save_pdf_context_enabled(enabled)
        except RuntimeError as error:
            self.assistant_status_label.setText("PDF setting error")
            self.assistant_status_label.setToolTip(str(error))
            return
        self.assistant_status_label.setToolTip(
            "PDF context is enabled." if enabled
            else "PDF context is disabled."
        )

    def _save_proxy_settings(self) -> None:
        settings = Socks5ProxySettings(
            enabled=self.socks5_proxy_checkbox.isChecked(),
            host=self.socks5_proxy_host_input.text().strip(),
            port=self.socks5_proxy_port_input.value(),
            username=self.socks5_proxy_username_input.text().strip(),
        )
        try:
            save_socks5_settings(
                settings,
                self.socks5_proxy_password_input.text(),
            )
        except ProxyConfigurationError as error:
            self.socks5_proxy_status_label.setText(str(error))
            self.socks5_proxy_status_label.setStyleSheet("color: #b42318;")
            return

        self.socks5_proxy_password_input.clear()
        self.socks5_proxy_status_label.setStyleSheet("color: #027a48;")
        if settings.enabled:
            self.socks5_proxy_status_label.setText(
                "SOCKS5 settings saved. Restart ClassroomAI to route all existing "
                "Gemini connections through this proxy."
            )
        else:
            self.socks5_proxy_status_label.setText(
                "SOCKS5 proxy disabled. Restart ClassroomAI to apply the change."
            )

    def _retry_wake_word_capture(self) -> None:
        if (
            self._wake_word_enabled
            and not self._capture_active
            and not self._playback_active
        ):
            self.audio_manager.refresh_devices()

    def _wake_word_status_changed(self, status: str) -> None:
        self.wake_word_status_label.setText(status)
        self.wake_word_status_label.setToolTip(status)
        if not self._voice_interaction_enabled:
            return
        if status.startswith("Wake-word detection failed"):
            self._set_voice_state(VoiceInteractionState.ERROR, status)
        elif "Listening locally" in status and not self._voice_turn_active:
            self._set_voice_state(VoiceInteractionState.WAKE_WORD_LISTENING, status)

    def _set_voice_state(
        self,
        state: VoiceInteractionState,
        detail: str,
    ) -> None:
        self._voice_state = state
        self.voice_state_label.setText(f"{state.value} · {detail}")
        color = {
            VoiceInteractionState.IDLE: "#667085",
            VoiceInteractionState.WAKE_WORD_LISTENING: "#027a48",
            VoiceInteractionState.QUESTION_LISTENING: "#175cd3",
            VoiceInteractionState.TRANSCRIBING: "#175cd3",
            VoiceInteractionState.THINKING: "#175cd3",
            VoiceInteractionState.SPEAKING: "#175cd3",
            VoiceInteractionState.ERROR: "#b42318",
        }[state]
        self.voice_state_label.setStyleSheet(
            f"color: {color}; font-weight: 600;"
        )
        self.voice_stop_button.setEnabled(
            self._voice_turn_active
            and (
                not self._voice_speaking
                or self.voice_interruption_checkbox.isChecked()
            )
        )

    def _voice_interruption_changed(self, _: bool) -> None:
        self.voice_stop_button.setEnabled(
            self._voice_turn_active
            and (
                not self._voice_speaking
                or self.voice_interruption_checkbox.isChecked()
            )
        )

    def _wake_word_detected(self, turn_id: int) -> None:
        del turn_id
        self._activate_assistant("Wake phrase detected")

    def _manual_assistant_activation(self) -> None:
        if self._voice_interaction_enabled:
            self.wake_word_service.manual_activate()
            return
        self._activate_assistant("Manually activated")

    def _voice_question_started(self, turn_id: int) -> None:
        if not self._voice_interaction_enabled:
            return
        if (
            self._voice_turn_active
            and self._active_voice_turn_id is not None
            and turn_id < self._active_voice_turn_id
        ):
            return
        if not self._voice_turn_active and turn_id <= self._latest_voice_turn_id:
            return

        if self._voice_turn_active and turn_id != self._active_voice_turn_id:
            self._cancel_voice_work_for_interrupt()
        if not self._voice_turn_active:
            self._voice_turn_active = True
            self._voice_resume_transcription = (
                self._listening_requested and self._transcription_stream_active
            )
            if self._transcription_stream_active:
                self.transcription_service.pause_capture()
                self._transcription_stream_active = False
        self._active_voice_turn_id = turn_id
        self._latest_voice_turn_id = max(self._latest_voice_turn_id, turn_id)
        self._set_voice_state(
            VoiceInteractionState.QUESTION_LISTENING,
            "Ask your question now; pause when you are finished.",
        )
        self._activate_assistant("Listening for your question")

    def _cancel_voice_work_for_interrupt(self) -> None:
        self.transcription_service.cancel_question_transcription()
        self.assistant_service.cancel_pending()
        self.speech_service.cancel()
        self.audio_manager.stop_playback()
        self._active_speech_generation = None
        self._speech_completion_timer.stop()
        self._speech_generation_finished = False
        self._speech_playback_seen = False
        self._speech_playback_completed = False
        self._speech_audio_duration_seconds = 0.0
        self._speech_completion_deadline = 0.0
        self._speech_turn_started_at = None
        self._tts_first_playback_recorded = False
        self._voice_speaking = False

    def _voice_question_ready(
        self,
        samples: object,
        sample_rate: int,
        turn_id: int,
    ) -> None:
        if (
            not self._voice_interaction_enabled
            or not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or not isinstance(samples, np.ndarray)
        ):
            return
        self._set_voice_state(
            VoiceInteractionState.TRANSCRIBING,
            "Transcribing the captured question with Gemini Live.",
        )
        started = self.transcription_service.transcribe_question(
            samples,
            sample_rate,
            turn_id,
        )
        if (
            not started
            and self._voice_turn_active
            and turn_id == self._active_voice_turn_id
        ):
            self._voice_question_failed(
                "Could not start question transcription.",
                turn_id,
            )

    def _voice_question_capture_failed(self, turn_id: int, message: str) -> None:
        if (
            self._voice_turn_active
            and turn_id == self._active_voice_turn_id
        ):
            self._voice_question_failed(message, turn_id)

    def _voice_question_transcribed(self, question: str, turn_id: int) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
        ):
            return
        normalized_question = question.strip()
        if not normalized_question:
            self._voice_question_failed(
                "No clear question was recognized.",
                turn_id,
            )
            return
        self._set_voice_state(
            VoiceInteractionState.THINKING,
            "Retrieving lecture context and asking Gemini.",
        )
        accepted = self.assistant_service.ask(
            normalized_question,
            self.transcription_service.get_recent_transcript(),
            detect_transcript_language(normalized_question),
            self.response_style_combo.currentText(),
            request_id=turn_id,
            pdf_reading_enabled=(
                self.pdf_context_enabled_checkbox.isChecked()
            ),
        )
        if not accepted:
            self._finish_voice_turn(
                VoiceInteractionState.ERROR,
                "Gemini could not accept the spoken question.",
            )
            return
        self._append_assistant_message("You (voice)", normalized_question)

    def _voice_question_failed(self, message: str, turn_id: int) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
        ):
            return
        self._append_assistant_message("Voice interaction", message)
        self._finish_voice_turn(VoiceInteractionState.ERROR, message)

    def _speech_status_changed(self, status: str) -> None:
        if self._voice_turn_active and "Generating speech" in status:
            self._set_voice_state(
                VoiceInteractionState.THINKING,
                status,
            )

    def _speech_audio_chunk_ready(
        self,
        samples: object,
        sample_rate: int,
        turn_id: int,
        generation: int,
    ) -> None:
        if (
            not self._voice_interaction_enabled
            or not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or generation != self._active_speech_generation
            or not isinstance(samples, np.ndarray)
            or sample_rate <= 0
        ):
            return
        output_device = self.output_device_combo.currentData()
        if not isinstance(output_device, int):
            self._speech_failed(
                "Select the VoiceMeeter virtual input in the speaker selector "
                "before enabling spoken responses.",
                turn_id,
                generation,
            )
            return
        volume = self.tts_volume_slider.value() / 100
        audio = np.clip(samples * volume, -1.0, 1.0).astype(np.float32, copy=False)
        self._voice_speaking = True
        self._set_voice_state(
            VoiceInteractionState.SPEAKING,
            "Streaming Gemini speech to the selected virtual output.",
        )
        self.audio_manager.select_output_device(output_device)
        self.audio_manager.queue_audio(audio, sample_rate)
        self._speech_audio_duration_seconds += (
            samples.shape[0] / sample_rate
        )

    def _speech_generation_completed(self, turn_id: int, generation: int) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or generation != self._active_speech_generation
        ):
            return
        self._mark_speech_audio_finished(turn_id, generation)

    def _speech_turn_completed(self, turn_id: int, generation: int) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or generation != self._active_speech_generation
        ):
            return
        self._mark_speech_audio_finished(turn_id, generation)

    def _mark_speech_audio_finished(
        self,
        turn_id: int,
        generation: int,
    ) -> None:
        self._speech_generation_finished = True
        self.audio_manager.end_audio_stream(turn_id, generation)
        if self._speech_playback_completed:
            self._finish_voice_turn(
                VoiceInteractionState.WAKE_WORD_LISTENING,
                "Answer finished. Waiting for the wake phrase.",
            )
            return
        playback_timeout = max(
            SPEECH_PLAYBACK_MIN_WATCHDOG_SECONDS,
            self._speech_audio_duration_seconds
            + SPEECH_PLAYBACK_DRAIN_GRACE_SECONDS,
        )
        self._speech_completion_deadline = monotonic() + playback_timeout
        self._speech_completion_timer.start()

    def _check_speech_playback_completion(self) -> None:
        if not self._voice_turn_active or not self._speech_generation_finished:
            self._speech_completion_timer.stop()
            return
        if self._speech_playback_completed:
            self._speech_completion_timer.stop()
            self._finish_voice_turn(
                VoiceInteractionState.WAKE_WORD_LISTENING,
                "Answer finished. Waiting for the wake phrase.",
            )
        elif monotonic() >= self._speech_completion_deadline:
            self._speech_completion_timer.stop()
            self._speech_failed(
                "Gemini generated speech, but the selected audio output did not play it.",
                (
                    self._active_voice_turn_id
                    if self._active_voice_turn_id is not None
                    else -1
                ),
                (
                    self._active_speech_generation
                    if self._active_speech_generation is not None
                    else -1
                ),
            )

    def _speech_failed(
        self,
        message: str,
        turn_id: int = -1,
        generation: int = -1,
    ) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or generation != self._active_speech_generation
        ):
            return
        self._append_assistant_message("Speech error", message)
        self.speech_service.cancel()
        self.audio_manager.stop_playback()
        self._finish_voice_turn(VoiceInteractionState.ERROR, message)

    def _stop_voice_response(self) -> None:
        if not self._voice_turn_active:
            return
        if self._voice_speaking and not self.voice_interruption_checkbox.isChecked():
            return
        self.transcription_service.cancel_question_transcription()
        self.assistant_service.cancel_pending()
        self.speech_service.cancel()
        self.audio_manager.stop_playback()
        self._finish_voice_turn(
            VoiceInteractionState.WAKE_WORD_LISTENING,
            "Interrupted. Waiting for the wake phrase.",
        )

    def _finish_voice_turn(
        self,
        state: VoiceInteractionState,
        detail: str,
    ) -> None:
        finished_turn_id = self._active_voice_turn_id
        was_speaking = self._voice_speaking
        self._voice_turn_active = False
        self._active_voice_turn_id = None
        self._active_speech_generation = None
        self._voice_speaking = False
        self._speech_completion_timer.stop()
        self._speech_generation_finished = False
        self._speech_playback_seen = False
        self._speech_playback_completed = False
        self._speech_audio_duration_seconds = 0.0
        self._speech_completion_deadline = 0.0
        self._speech_turn_started_at = None
        self._tts_first_playback_recorded = False
        self.voice_stop_button.setEnabled(False)
        if was_speaking:
            self.audio_manager.stop_playback()
        if (
            self._voice_resume_transcription
            and self._listening_requested
            and self._capture_active
        ):
            self.transcription_service.start_capture(self._sample_rate)
            self._transcription_stream_active = True
        self._voice_resume_transcription = False
        if self._voice_interaction_enabled:
            self._set_voice_state(
                VoiceInteractionState.WAKE_WORD_LISTENING
                if state != VoiceInteractionState.ERROR
                else state,
                detail,
            )
            if state == VoiceInteractionState.ERROR and finished_turn_id is not None:
                QTimer.singleShot(
                    2_500,
                    lambda: self.wake_word_service.return_to_wake_listening(
                        finished_turn_id
                    )
                    if self._voice_interaction_enabled
                    else None,
                )
            else:
                self.wake_word_service.return_to_wake_listening(finished_turn_id)
        else:
            self._set_voice_state(VoiceInteractionState.IDLE, detail)

    def _activate_assistant(self, reason: str) -> None:
        prompt = (
            f"{reason} — speak your question."
            if self._voice_interaction_enabled
            else f"{reason} — enter your question."
        )
        self.wake_word_activation_label.setText(prompt)
        self.wake_word_activation_label.setStyleSheet(
            "color: #027a48; font-weight: 600;"
        )
        if not self._voice_interaction_enabled:
            self.assistant_question_input.setFocus(Qt.FocusReason.OtherFocusReason)
        self._activation_reset_timer.start()

    def _reset_assistant_activation(self) -> None:
        self.wake_word_activation_label.setText("Assistant not activated")
        self.wake_word_activation_label.setStyleSheet("")

    def _wake_word_failed(self, message: str) -> None:
        self.device_error_label.setText(message)
        self.wake_word_enabled_checkbox.blockSignals(True)
        self.wake_word_enabled_checkbox.setChecked(False)
        self.wake_word_enabled_checkbox.blockSignals(False)
        self._set_wake_word_enabled(False)
        self._wake_word_status_changed(message)
        self._set_voice_state(VoiceInteractionState.ERROR, message)

    def _transcription_status_changed(self, status: str, detail: str) -> None:
        self._set_transcription_status(status, detail)

    def _set_transcription_status(self, status: str, detail: str) -> None:
        self.transcription_status_label.setText(status)
        self.transcription_status_label.setToolTip(detail)
        self.transcription_detail_label.setText(detail)
        status_colors = {
            "Listening": "#027a48",
            "Processing": "#175cd3",
            "Stopped": "#667085",
            "Error": "#b42318",
        }
        color = status_colors.get(status, "#667085")
        self.transcription_status_label.setStyleSheet(
            f"color: {color}; font-weight: 600;"
        )

    def _transcription_language_changed(self, language: str) -> None:
        self.transcription_language_label.setText(
            f"Detected language: {language}"
        )

    def _transcription_usage_changed(self, usage: str) -> None:
        self.transcription_usage_label.setText(usage)

    def _transcription_segment_ready(self, segment: object) -> None:
        started = monotonic()
        try:
            self._render_transcription_segment(segment)
        finally:
            self.performance_diagnostics.record_ui_update(
                "transcript_widget_ms",
                (monotonic() - started) * 1_000,
            )

    def _render_transcription_segment(self, segment: object) -> None:
        if segment is None:
            self.transcription_view.clear()
            self.transcription_language_label.setText("Detected language: —")
            self.document_search_timer.stop()
            self.document_library.search("")
            return
        if not isinstance(segment, TranscriptSegment):
            return
        timestamp = segment.timestamp.astimezone().strftime("%H:%M:%S")
        cursor = self.transcription_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.transcription_view.document().isEmpty():
            cursor.insertBlock()

        block_format = QTextBlockFormat()
        is_persian = segment.language.startswith(("Persian", "Mixed"))
        block_format.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if is_persian
            else Qt.LayoutDirection.LeftToRight
        )
        cursor.setBlockFormat(block_format)
        cursor.insertText(
            f"\u2066Lecture: [{timestamp}] {segment.language}:\u2069 "
            f"{segment.text}"
        )
        self.transcription_view.setTextCursor(cursor)
        self.document_search_timer.start()

    def _add_documents(self) -> None:
        selected_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Add course PDFs",
            str(DOCUMENTS_DIRECTORY),
            "PDF files (*.pdf)",
        )
        if selected_paths:
            self.document_library.add_pdfs(selected_paths)

    def _remove_selected_document(self) -> None:
        selected_item = self.document_list.currentItem()
        if selected_item is None:
            self._document_status_changed("Select a PDF to remove.")
            return
        document_path = selected_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(document_path, str):
            return
        confirmation = QMessageBox.question(
            self,
            "Remove course PDF",
            "Remove this PDF from the ClassroomAI documents folder?\n\n"
            "The file will be deleted from that folder.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirmation == QMessageBox.StandardButton.Yes:
            self.document_library.remove_pdf(document_path)

    def _refresh_document_index(self) -> None:
        self.document_library.scan_documents()

    def _confirm_vision_indexing(self, plan: object) -> None:
        if not isinstance(plan, VisionIndexPlan):
            self._document_operation_failed(
                "The PDF vision estimate was invalid; no page images were sent."
            )
            self.document_library.confirm_vision_indexing(plan, False)
            return

        pages_by_document: dict[str, list[int]] = {}
        for page in plan.uncached_pages:
            pages_by_document.setdefault(page.document_name, []).append(
                page.page_number
            )
        details = "\n".join(
            f"{name}: {len(page_numbers)} page(s)"
            for name, page_numbers in sorted(
                pages_by_document.items(),
                key=lambda item: item[0].casefold(),
            )
        )
        confirmation = QMessageBox(self)
        confirmation.setWindowTitle("Analyze scanned course pages?")
        confirmation.setIcon(QMessageBox.Icon.Question)
        confirmation.setText(
            f"{len(plan.uncached_pages)} uncached page(s) will be sent to Google "
            f"Gemini ({VISION_MODEL}) as images for extraction."
        )
        confirmation.setInformativeText(
            f"Estimated paid-tier cost: about ${plan.estimated_cost_usd:.4f}. "
            "This is approximate; image tokenization, generated text, current "
            "pricing, and your account tier affect the actual charge. Free-tier "
            "availability may apply. Cached pages will not be sent again."
        )
        confirmation.setDetailedText(
            "The rendered page images are sent to Google only if you choose Yes. "
            "The extracted text and page metadata are cached locally.\n\n"
            f"{details}"
        )
        confirmation.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        confirmation.setDefaultButton(QMessageBox.StandardButton.No)
        approved = (
            confirmation.exec() == QMessageBox.StandardButton.Yes
        )
        self.document_library.confirm_vision_indexing(plan, approved)

    def _vision_confirmation_pending_changed(self, pending: bool) -> None:
        self.add_documents_button.setEnabled(not pending)
        self.remove_document_button.setEnabled(not pending)
        self.refresh_documents_button.setEnabled(not pending)

    def _documents_changed(self, documents: object) -> None:
        if not isinstance(documents, (list, tuple)):
            self._document_operation_failed("Document index returned invalid data.")
            return
        self.document_list.clear()
        for document in documents:
            if not isinstance(document, DocumentInfo):
                continue
            details = (
                f"{document.name} · {document.page_count} page(s) · "
                f"{document.chunk_count} passage(s)"
            )
            if document.vision_page_count:
                details += f" · Gemini vision: {document.vision_page_count} page(s)"
            if document.ocr_pages:
                details += (
                    " · OCR required on page(s) "
                    + ", ".join(map(str, document.ocr_pages))
                )
            if document.error:
                details += f" · Error: {document.error}"
            item = QListWidgetItem(details)
            item.setData(Qt.ItemDataRole.UserRole, document.path)
            item.setToolTip(document.path)
            self.document_list.addItem(item)
        if not documents:
            self.document_list.addItem("No PDFs found. Add course PDFs to begin.")
        self.document_search_timer.start()

    def _document_matches_changed(self, matches: object) -> None:
        started = monotonic()
        try:
            self._render_document_matches(matches)
        finally:
            self.performance_diagnostics.record_ui_update(
                "document_matches_widget_ms",
                (monotonic() - started) * 1_000,
            )

    def _render_document_matches(self, matches: object) -> None:
        if not isinstance(matches, (list, tuple)):
            self._document_operation_failed("Document search returned invalid data.")
            return
        self.document_matches_list.clear()
        if not matches:
            self.document_matches_list.addItem(
                "No relevant passages found for the recent lecture."
            )
            self.document_passage_view.clear()
            return

        for match in matches:
            if not isinstance(match, SearchMatch):
                continue
            heading = match.chunk.heading or "No heading detected"
            item = QListWidgetItem(
                f"{match.chunk.document_name} · Page {match.chunk.page_number} "
                f"· {heading}"
            )
            item.setData(Qt.ItemDataRole.UserRole, match)
            self.document_matches_list.addItem(item)
        if self.document_matches_list.count():
            self.document_matches_list.setCurrentRow(0)

    def _document_match_selected(
        self,
        current: QListWidgetItem | None,
        previous: QListWidgetItem | None,
    ) -> None:
        del previous
        if current is None:
            self.document_passage_view.clear()
            return
        match = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(match, SearchMatch):
            self.document_passage_view.clear()
            return
        heading = match.chunk.heading or "No heading detected"
        self.document_passage_view.setPlainText(
            f"{match.chunk.document_name} · Page {match.chunk.page_number}\n"
            f"{heading}\n\n{match.chunk.text}"
        )

    def _document_status_changed(self, status: str) -> None:
        self.document_status_label.setText(status)
        if status.startswith(
            (
                "Checking course PDFs",
                "Adding and indexing selected PDFs",
                "Removing the selected PDF",
                "Analyzing confirmed PDF pages",
            )
        ):
            self.document_progress_bar.setRange(0, 0)
            self.document_progress_bar.setFormat("Preparing PDF analysis…")
            self.document_progress_bar.setVisible(True)
        elif status.startswith("Waiting for your approval"):
            self.document_progress_bar.setVisible(False)
        elif status.startswith("Gemini vision:"):
            return
        else:
            self.document_progress_bar.setVisible(False)

    def _document_progress_changed(self, progress: object) -> None:
        if not isinstance(progress, VisionProgress):
            return
        self.document_progress_bar.setRange(0, progress.total_pages)
        self.document_progress_bar.setValue(progress.completed_pages)
        self.document_progress_bar.setFormat(
            f"Analyzing PDF pages: {progress.completed_pages}/"
            f"{progress.total_pages} · batch "
            f"{progress.batch_number}/{progress.batch_count}"
        )
        self.document_progress_bar.setVisible(True)

    def _document_operation_failed(self, message: str) -> None:
        current_status = self.document_status_label.text()
        self.document_status_label.setText(
            f"{current_status}\nWarning: {message}"
            if current_status
            else f"Warning: {message}"
        )

    def _search_lecture_context(self) -> None:
        segments = self.transcription_service.get_recent_transcript()
        query = " ".join(segment.text for segment in segments[-8:])[-2_500:]
        self.document_library.search(query)

    def _refresh_performance_panel(self) -> None:
        now = monotonic()
        elapsed = now - self._last_ui_sample_at
        self._last_ui_sample_at = now
        if elapsed > 0:
            self.performance_diagnostics.record(
                "ui_timer_lag_ms",
                max(0.0, elapsed - 1.0) * 1_000,
            )
        snapshot = self.performance_diagnostics.snapshot()
        if not snapshot.get("enabled"):
            for label in self.performance_labels.values():
                label.setText("Diagnostics disabled")
            self.performance_log_path_label.setText(
                "Periodic diagnostic logging is disabled."
            )
            return

        values = snapshot["values"]
        averages = snapshot["averages"]
        counters = snapshot["counters"]

        def metric(name: str, average: bool = True) -> float:
            source = averages if average else values
            return float(source.get(name, values.get(name, 0.0)))

        ui_count = int(counters.get("ui_updates", 0))
        ui_rate = max(0, ui_count - self._last_ui_update_count) / max(
            elapsed,
            0.001,
        )
        self._last_ui_update_count = ui_count
        capture_ms = metric("capture_to_submission_ms")
        callback_ms = metric("audio_callback_ms")
        self.performance_labels["capture"].setText(
            f"Capture → send {capture_ms:.1f} ms · callback {callback_ms:.2f} ms"
        )
        self.performance_labels["transcription"].setText(
            f"End-to-end {metric('transcription_latency_ms'):.0f} ms · "
            f"pending {int(values.get('pending_transcription_batches', 0))} batch(es)"
        )
        self.performance_labels["gemini"].setText(
            f"Answer {metric('gemini_assistant_request_ms') / 1_000:.2f} s · "
            f"first text {metric('gemini_assistant_first_chunk_ms'):.0f} ms · "
            f"first sentence {metric('gemini_assistant_first_sentence_ms'):.0f} ms · "
            f"answer complete {metric('gemini_assistant_answer_complete_ms'):.0f} ms · "
            f"{int(values.get('gemini_assistant_chunk_count', 0))} chunk(s) · "
            f"{int(values.get('gemini_assistant_response_characters', 0))} chars · "
            f"question {metric('gemini_transcription_request_ms') / 1_000:.2f} s · "
            f"speech {metric('gemini_speech_request_ms') / 1_000:.2f} s · "
            f"first TTS request {metric('gemini_tts_first_request_ms'):.0f} ms · "
            f"first TTS audio {metric('gemini_tts_first_audio_ms'):.0f} ms · "
            f"first playback {metric('gemini_tts_first_playback_ms'):.0f} ms · "
            f"vision {metric('gemini_vision_request_ms') / 1_000:.2f} s · "
            f"audio send {metric('gemini_send_ms'):.1f} ms"
        )
        self.performance_labels["queues"].setText(
            f"Capture {int(values.get('capture_queue_depth', 0))} · "
            f"subscriber {int(values.get('subscriber_queue_depth', 0))} · "
            f"backlog {metric('audio_backlog_age_ms'):.0f} ms"
        )
        self.performance_labels["search"].setText(
            f"{metric('document_search_ms'):.1f} ms · "
            f"{int(counters.get('pending_document_searches', 0))} pending · "
            f"{int(counters.get('stale_search_results_discarded', 0))} stale · "
            f"{int(counters.get('queued_tasks', 0))} task(s)"
        )
        dropped = (
            int(values.get("audio_dropped_chunks", 0))
            + int(counters.get("subscriber_dropped_chunks", 0))
            + int(counters.get("playback_audio_dropped_chunks", 0))
        )
        self.performance_labels["drops"].setText(
            f"{dropped} audio chunk(s) · "
            f"{int(counters.get('portaudio_input_overruns', 0))} input overrun(s) · "
            f"{int(counters.get('transcription_failures', 0))} transcription failure(s)"
        )
        self.performance_labels["resources"].setText(
            f"{metric('cpu_percent', average=False):.1f}% · "
            f"{metric('memory_mb', average=False):.1f} MB "
            f"(Δ {metric('memory_growth_mb', average=False):+.1f} MB) · "
            f"{int(values.get('active_worker_threads', 0))} workers"
        )
        self.performance_labels["ui"].setText(
            f"Timer lag {metric('ui_timer_lag_ms', average=False):.1f} ms · "
            f"transcript {metric('transcript_widget_ms'):.2f} ms · "
            f"matches {metric('document_matches_widget_ms'):.2f} ms · "
            f"{ui_rate:.1f} transcript/match updates/s"
        )
        if metric("ui_timer_lag_ms", average=False) >= 50:
            self.performance_diagnostics.increment("long_gui_operations")
        self.performance_log_path_label.setText(
            f"Periodic, content-free summaries: {self.performance_diagnostics.log_path} · "
            f"{int(counters.get('long_gui_operations', 0))} GUI operation(s) ≥50 ms"
        )

    def _set_performance_diagnostics_enabled(self, enabled: bool) -> None:
        self.performance_diagnostics.set_enabled(enabled)
        if not enabled:
            for label in self.performance_labels.values():
                label.setText("Diagnostics disabled")
            self.performance_log_path_label.setText(
                "Periodic diagnostic logging is disabled."
            )

    def _assistant_question_changed(self) -> None:
        self.assistant_send_button.setEnabled(
            bool(self.assistant_question_input.toPlainText().strip())
            and self.assistant_status_label.text() != "Thinking…"
        )

    def _send_assistant_question(self) -> None:
        question = self.assistant_question_input.toPlainText().strip()
        if not question:
            return
        accepted = self.assistant_service.ask(
            question,
            self.transcription_service.get_recent_transcript(),
            self.language_combo.currentText(),
            self.response_style_combo.currentText(),
            pdf_reading_enabled=(
                self.pdf_context_enabled_checkbox.isChecked()
            ),
        )
        if not accepted:
            return
        self._append_assistant_message("You", question)
        self.assistant_question_input.clear()

    def _assistant_pending_changed(self, pending: bool) -> None:
        self.assistant_status_label.setText(
            "Thinking…" if pending else "Ready"
        )
        if pending and self._voice_turn_active:
            self._set_voice_state(
                VoiceInteractionState.THINKING,
                "Gemini is preparing an answer.",
            )
        self.assistant_send_button.setEnabled(
            not pending
            and bool(self.assistant_question_input.toPlainText().strip())
        )

    def _assistant_stream_started(
        self,
        request_id: int | None,
        generation: int,
    ) -> None:
        if (
            request_id is not None
            and (
                not self._voice_turn_active
                or request_id != self._active_voice_turn_id
            )
        ):
            return
        self._active_assistant_generation = generation
        self._active_assistant_request_id = request_id
        self._assistant_stream_start = None
        self._assistant_stream_end = None

    def _assistant_answer_chunk_ready(
        self,
        chunk: str,
        request_id: int | None,
        generation: int,
    ) -> None:
        if (
            generation != self._active_assistant_generation
            or request_id != self._active_assistant_request_id
            or not chunk
        ):
            return
        if (
            request_id is not None
            and (
                not self._voice_turn_active
                or request_id != self._active_voice_turn_id
            )
        ):
            return
        if self._assistant_stream_start is None:
            self._begin_assistant_stream(chunk)
        else:
            self._append_assistant_stream_chunk(chunk)

    def _assistant_answer_sentence_ready(
        self,
        sentence: str,
        request_id: int | None,
        generation: int,
    ) -> None:
        if (
            request_id is None
            or not self._voice_turn_active
            or request_id != self._active_voice_turn_id
            or generation != self._active_assistant_generation
        ):
            return
        if self._active_speech_generation is None:
            self._speech_generation_finished = False
            self._speech_playback_seen = False
            self._speech_playback_completed = False
            self._speech_audio_duration_seconds = 0.0
            self._voice_speaking = False
            self._speech_turn_started_at = monotonic()
            self._tts_first_playback_recorded = False
            speech_generation = self.speech_service.begin_turn(request_id)
            if speech_generation is None:
                self._finish_voice_turn(
                    VoiceInteractionState.ERROR,
                    "Could not start Gemini incremental speech.",
                )
                return
            self._active_speech_generation = speech_generation
        if not self.speech_service.enqueue_sentence(
            sentence,
            self.tts_voice_combo.currentText(),
            self.tts_speed_spinbox.value(),
            turn_id=request_id,
            generation=self._active_speech_generation,
        ):
            # The speech service already emits a content-free, turn-scoped
            # error. Continue accepting later sentences; finish_turn will
            # establish EOS after Gemini and all accepted jobs complete.
            return

    def _begin_assistant_stream(self, chunk: str) -> None:
        cursor = self.assistant_conversation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.assistant_conversation_view.document().isEmpty():
            cursor.insertBlock()
        block_format = QTextBlockFormat()
        block_format.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if self._contains_persian(chunk)
            else Qt.LayoutDirection.LeftToRight
        )
        cursor.setBlockFormat(block_format)
        self._assistant_stream_start = cursor.position()
        cursor.insertText("Gemini: ")
        cursor.insertText(chunk)
        self._assistant_stream_end = cursor.position()
        self.assistant_conversation_view.setTextCursor(cursor)

    def _append_assistant_stream_chunk(self, chunk: str) -> None:
        cursor = self.assistant_conversation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(chunk)
        self._assistant_stream_end = cursor.position()
        self.assistant_conversation_view.setTextCursor(cursor)

    def _replace_assistant_stream(self, answer: str) -> bool:
        if (
            self._assistant_stream_start is None
            or self._assistant_stream_end is None
        ):
            return False
        cursor = self.assistant_conversation_view.textCursor()
        cursor.setPosition(self._assistant_stream_start)
        cursor.setPosition(
            self._assistant_stream_end,
            QTextCursor.MoveMode.KeepAnchor,
        )
        cursor.removeSelectedText()
        cursor.insertText(f"Gemini: {answer.strip()}")
        self.assistant_conversation_view.setTextCursor(cursor)
        self._clear_assistant_stream_state()
        return True

    def _clear_assistant_stream_state(self) -> None:
        self._active_assistant_generation = None
        self._active_assistant_request_id = None
        self._assistant_stream_start = None
        self._assistant_stream_end = None

    def _discard_assistant_stream(self) -> None:
        if (
            self._assistant_stream_start is not None
            and self._assistant_stream_end is not None
        ):
            cursor = self.assistant_conversation_view.textCursor()
            cursor.setPosition(self._assistant_stream_start)
            cursor.setPosition(
                self._assistant_stream_end,
                QTextCursor.MoveMode.KeepAnchor,
            )
            cursor.removeSelectedText()
            self.assistant_conversation_view.setTextCursor(cursor)
        self._clear_assistant_stream_state()

    def _assistant_conversation_cleared(self) -> None:
        self.assistant_conversation_view.clear()
        self._clear_assistant_stream_state()

    def _assistant_answer_ready(self, result: object) -> None:
        if not isinstance(result, AssistantReply):
            self._assistant_error("Gemini returned an invalid answer.")
            return
        if result.request_id is not None and (
            not self._voice_turn_active
            or result.request_id != self._active_voice_turn_id
        ):
            return
        if (
            result.generation is not None
            and result.generation != self._active_assistant_generation
        ):
            return
        if not self._replace_assistant_stream(result.answer):
            self._append_assistant_message("ClassroomAI", result.answer)
        self._clear_assistant_stream_state()
        if result.references:
            citations = "\n".join(
                f"[{index}] {reference.citation}"
                for index, reference in enumerate(result.references, start=1)
            )
            self._append_assistant_message("PDF references", citations)
        active_turn_id = self._active_voice_turn_id
        if (
            self._voice_turn_active
            and active_turn_id is not None
            and result.request_id == active_turn_id
        ):
            self._speech_generation_finished = False
            self._speech_playback_seen = False
            self._speech_playback_completed = False
            self._speech_audio_duration_seconds = 0.0
            self._voice_speaking = False
            if self._active_speech_generation is None:
                speech_generation = self.speech_service.begin_turn(active_turn_id)
                if speech_generation is None:
                    self._finish_voice_turn(
                        VoiceInteractionState.ERROR,
                        "Could not start Gemini incremental speech.",
                    )
                    return
                self._active_speech_generation = speech_generation
            if not self.speech_service.finish_turn(
                active_turn_id,
                self._active_speech_generation,
            ):
                self._finish_voice_turn(
                    VoiceInteractionState.ERROR,
                    "Could not finish Gemini incremental speech.",
                )

    def _voice_assistant_failed(
        self,
        message: str,
        request_id: int,
        generation: int,
    ) -> None:
        if (
            not self._voice_turn_active
            or request_id != self._active_voice_turn_id
            or generation != self._active_assistant_generation
        ):
            return
        self._discard_assistant_stream()
        self._append_assistant_message("Voice interaction", message)
        self.speech_service.cancel()
        self.audio_manager.stop_playback()
        self._finish_voice_turn(VoiceInteractionState.ERROR, message)

    def _assistant_error(self, message: str) -> None:
        self.assistant_status_label.setText("Error")
        self.assistant_status_label.setToolTip(message)
        self._discard_assistant_stream()
        self._append_assistant_message("Assistant error", message)
        self.assistant_send_button.setEnabled(
            bool(self.assistant_question_input.toPlainText().strip())
        )

    def _append_assistant_message(self, speaker: str, message: str) -> None:
        cursor = self.assistant_conversation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.assistant_conversation_view.document().isEmpty():
            cursor.insertBlock()
        block_format = QTextBlockFormat()
        is_persian = any(
            "\u0600" <= character <= "\u06ff"
            or "\u0750" <= character <= "\u077f"
            or "\u08a0" <= character <= "\u08ff"
            for character in message
        )
        block_format.setLayoutDirection(
            Qt.LayoutDirection.RightToLeft
            if is_persian
            else Qt.LayoutDirection.LeftToRight
        )
        cursor.setBlockFormat(block_format)
        label = {
            "You": "Question",
            "You (voice)": "Question",
            "ClassroomAI": "Gemini",
        }.get(speaker, speaker)
        cursor.insertText(f"{label}: {message.strip()}")
        self.assistant_conversation_view.setTextCursor(cursor)

    @staticmethod
    def _contains_persian(text: str) -> bool:
        return any(
            "\u0600" <= character <= "\u06ff"
            or "\u0750" <= character <= "\u077f"
            or "\u08a0" <= character <= "\u08ff"
            for character in text
        )

    def _clear_conversation(self) -> None:
        self.transcription_service.clear_transcript()
        self.assistant_service.clear_conversation()

    def _clear_assistant_conversation(self) -> None:
        self._clear_conversation()

    def _clear_transcript(self) -> None:
        self._clear_conversation()

    def _transcription_failed(self, message: str) -> None:
        self._pending_transcription_start = False
        self._listening_requested = False
        self._transcription_error = True
        self._transcription_stream_active = False
        self.listen_button.setText("Start listening")
        self.listen_button.setEnabled(
            self.input_device_combo.currentData() is not None
        )
        self.device_error_label.setText(message)
        self._set_transcription_status("Error", message)
        if not self._wake_word_enabled:
            self.audio_manager.stop_capture()
        self._update_status()

    def _playback_state_changed(self, active: bool) -> None:
        self._playback_active = active
        self.test_output_button.setEnabled(
            not active and self.output_device_combo.currentData() is not None
        )
        self.stop_playback_button.setEnabled(active)
        if active and self._voice_speaking and self._voice_turn_active:
            self._speech_playback_seen = True
            self._set_voice_state(
                VoiceInteractionState.SPEAKING,
                "Playing the Gemini answer.",
            )
            if (
                not self._tts_first_playback_recorded
                and self._speech_turn_started_at is not None
            ):
                self._tts_first_playback_recorded = True
                self.performance_diagnostics.record_tts_first_playback(
                    (monotonic() - self._speech_turn_started_at) * 1_000
                )
        if not active:
            self.output_level_bar.setValue(0)
        self._update_status()

    def _speech_playback_finished(self, turn_id: int, generation: int) -> None:
        if (
            not self._voice_turn_active
            or turn_id != self._active_voice_turn_id
            or generation != self._active_speech_generation
        ):
            return
        self._speech_playback_completed = True
        if self._speech_generation_finished:
            self._speech_completion_timer.stop()
            self._finish_voice_turn(
                VoiceInteractionState.WAKE_WORD_LISTENING,
                "Answer finished. Waiting for the wake phrase.",
            )

    def _update_status(self) -> None:
        if self._playback_active:
            text = "Speaking"
            color = "#175cd3"
            background = "#eff8ff"
        elif self._capture_active and self._listening_requested:
            text = f"Listening · {self._sample_rate:,} Hz"
            color = "#027a48"
            background = "#ecfdf3"
        elif self._capture_active and self._wake_word_enabled:
            text = f"Wake word · {self._sample_rate:,} Hz"
            color = "#027a48"
            background = "#ecfdf3"
        elif self._capture_active:
            text = f"Microphone active · {self._sample_rate:,} Hz"
            color = "#027a48"
            background = "#ecfdf3"
        elif self._listening_requested:
            text = "Listening paused"
            color = "#b54708"
            background = "#fffaeb"
        elif self._wake_word_enabled:
            text = "Wake word waiting"
            color = "#b54708"
            background = "#fffaeb"
        else:
            text = "Stopped"
            color = "#667085"
            background = "#f2f4f7"
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"QLabel {{ color: {color}; background: {background}; "
            "border-radius: 12px; padding: 6px 12px; font-weight: 600; }"
        )

    @staticmethod
    def _update_level(progress: QProgressBar, level: float) -> None:
        progress.setValue(max(0, min(1_000, round(level * 1_000))))

    def _show_audio_error(self, message: str) -> None:
        self.device_error_label.setText(message)

    def _save_application_settings(self) -> None:
        input_device = self.input_device_combo.currentData()
        output_device = self.output_device_combo.currentData()
        settings = ApplicationSettings(
            input_device_index=(
                input_device if isinstance(input_device, int) else None
            ),
            output_device_index=(
                output_device if isinstance(output_device, int) else None
            ),
            diagnostics_enabled=(
                self.performance_diagnostics_checkbox.isChecked()
            ),
            wake_word_enabled=self.wake_word_enabled_checkbox.isChecked(),
            question_silence_timeout_seconds=(
                self.question_silence_timeout_spinbox.value()
            ),
            tts_voice=self.tts_voice_combo.currentText(),
            tts_speed=self.tts_speed_spinbox.value(),
            tts_volume=self.tts_volume_slider.value(),
            voice_interruption_enabled=(
                self.voice_interruption_checkbox.isChecked()
            ),
            language=self.language_combo.currentText(),
            response_style=self.response_style_combo.currentText(),
        )
        try:
            save_application_settings(settings)
        except RuntimeError as error:
            QMessageBox.warning(
                self,
                "Settings error",
                str(error),
            )

    def closeEvent(self, event: QCloseEvent) -> None:
        self._save_application_settings()
        self.document_library.close()
        self.assistant_service.shutdown()
        self.transcription_service.shutdown()
        self.speech_service.shutdown()
        self.wake_word_service.shutdown()
        if self._wake_audio_subscription is not None:
            self.audio_manager.unsubscribe_capture_chunks(
                self._wake_audio_subscription
            )
        self.audio_manager.shutdown()
        self.performance_refresh_timer.stop()
        self.performance_diagnostics.close()
        super().closeEvent(event)
