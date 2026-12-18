"""Desktop interface for selecting devices and testing audio streams."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from audio.devices import AudioDevice, AudioDevices
from audio.manager import AudioManager
from config import (
    DEFAULT_LANGUAGE,
    DEFAULT_RESPONSE_STYLE,
    LANGUAGES,
    RESPONSE_STYLES,
)


class MainWindow(QMainWindow):
    """Main window with live device discovery, capture, and playback tests."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ClassroomAI")
        self.setMinimumSize(540, 610)
        self._listening_requested = False
        self._capture_active = False
        self._playback_active = False
        self._sample_rate = 0
        self._device_scan_completed = False
        self._startup_scan_attempts = 0

        self.input_device_combo = QComboBox()
        self.input_device_combo.setObjectName("inputDeviceCombo")
        self.output_device_combo = QComboBox()
        self.output_device_combo.setObjectName("outputDeviceCombo")

        self.refresh_button = QPushButton("Refresh devices")
        self.refresh_button.clicked.connect(self.refresh_audio_devices)
        self.listen_button = QPushButton("Start listening")
        self.listen_button.setObjectName("listenButton")
        self.listen_button.setToolTip(
            "Capture short in-memory audio chunks; no audio is saved to disk."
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

        self.language_combo = QComboBox()
        self.language_combo.addItems(LANGUAGES)
        self.language_combo.setCurrentText(DEFAULT_LANGUAGE)
        self.language_combo.setObjectName("languageCombo")

        self.response_style_combo = QComboBox()
        self.response_style_combo.addItems(RESPONSE_STYLES)
        self.response_style_combo.setCurrentText(DEFAULT_RESPONSE_STYLE)
        self.response_style_combo.setObjectName("responseStyleCombo")

        self._build_layout()
        self.input_device_combo.currentIndexChanged.connect(
            self._input_device_selected
        )
        self.output_device_combo.currentIndexChanged.connect(
            self._output_device_selected
        )

        self.audio_manager = AudioManager()
        self.audio_manager.devices_ready.connect(self._devices_ready)
        self.audio_manager.capture_state_changed.connect(self._capture_state_changed)
        self.audio_manager.playback_state_changed.connect(self._playback_state_changed)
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
        self._startup_retry_timer = QTimer(self)
        self._startup_retry_timer.setInterval(350)
        self._startup_retry_timer.timeout.connect(self._retry_startup_device_scan)
        self._startup_retry_timer.start()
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

    def _build_layout(self) -> None:
        central_widget = QWidget()
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(28, 24, 28, 24)
        root_layout.setSpacing(16)

        title = QLabel("ClassroomAI")
        title.setStyleSheet("font-size: 24px; font-weight: 700; color: #101828;")
        subtitle = QLabel("Phase 2 · Audio management")
        subtitle.setStyleSheet("color: #667085;")

        header_layout = QHBoxLayout()
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)

        audio_group = QGroupBox("Audio devices and levels")
        audio_form = QFormLayout(audio_group)
        audio_form.setSpacing(10)
        audio_form.addRow("Input device", self.input_device_combo)
        audio_form.addRow("Input level", self.input_level_bar)
        audio_form.addRow("Output device", self.output_device_combo)
        audio_form.addRow("Output level", self.output_level_bar)

        device_actions = QHBoxLayout()
        device_actions.addWidget(self.refresh_button)
        device_actions.addWidget(self.test_output_button)
        device_actions.addWidget(self.stop_playback_button)
        audio_form.addRow("", device_actions)
        audio_form.addRow("", self.device_error_label)

        settings_group = QGroupBox("Basic settings")
        settings_form = QFormLayout(settings_group)
        settings_form.setSpacing(10)
        settings_form.addRow("Language", self.language_combo)
        settings_form.addRow("Response style", self.response_style_combo)

        phase_note = QLabel(
            "Audio is processed in short, bounded in-memory chunks and is never "
            "saved. Capture pauses during playback to reduce feedback."
        )
        phase_note.setWordWrap(True)
        phase_note.setStyleSheet(
            "color: #475467; background: #f9fafb; "
            "border: 1px solid #eaecf0; border-radius: 6px; padding: 10px;"
        )

        root_layout.addLayout(header_layout)
        root_layout.addWidget(subtitle)
        root_layout.addWidget(audio_group)
        root_layout.addWidget(settings_group)
        root_layout.addWidget(phase_note)
        root_layout.addStretch()
        root_layout.addWidget(self.listen_button)

        self.setCentralWidget(central_widget)
        self.setStyleSheet(
            "QMainWindow { background: white; }"
            "QGroupBox { font-weight: 600; border: 1px solid #d0d5dd; "
            "border-radius: 8px; margin-top: 10px; padding: 14px 12px 12px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }"
            "QComboBox, QPushButton { min-height: 34px; padding: 0 10px; }"
            "QProgressBar { min-height: 20px; text-align: center; "
            "border: 1px solid #d0d5dd; border-radius: 4px; }"
            "QProgressBar::chunk { background: #12b76a; border-radius: 3px; }"
            "QPushButton { border: 1px solid #d0d5dd; border-radius: 6px; "
            "background: #ffffff; }"
            "QPushButton:hover { background: #f2f4f7; }"
            "QPushButton:disabled { color: #98a2b3; background: #f2f4f7; }"
            "#listenButton { color: white; background: #175cd3; "
            "border-color: #175cd3; font-weight: 600; }"
            "#listenButton:hover { background: #1849a9; }"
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
            old_input, devices.default_input, devices.inputs
        )
        output_index = self._preferred_device(
            old_output, devices.default_output, devices.outputs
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
            if selected_index is not None:
                combo.setCurrentIndex(combo.findData(selected_index))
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
        self.listen_button.setEnabled(False)
        if self._listening_requested:
            self.audio_manager.stop_capture()
        else:
            self.audio_manager.select_input_device(
                self.input_device_combo.currentData()
            )
            self.audio_manager.start_capture()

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
        self._listening_requested = requested
        self.listen_button.setText(
            "Stop listening" if requested else "Start listening"
        )
        self.listen_button.setEnabled(
            requested or self.input_device_combo.currentData() is not None
        )
        if not active:
            self.input_level_bar.setValue(0)
        self._update_status()

    def _playback_state_changed(self, active: bool) -> None:
        self._playback_active = active
        self.test_output_button.setEnabled(
            not active and self.output_device_combo.currentData() is not None
        )
        self.stop_playback_button.setEnabled(active)
        if not active:
            self.output_level_bar.setValue(0)
        self._update_status()

    def _update_status(self) -> None:
        if self._playback_active:
            text = "Speaking"
            color = "#175cd3"
            background = "#eff8ff"
        elif self._capture_active:
            text = f"Listening · {self._sample_rate:,} Hz"
            color = "#027a48"
            background = "#ecfdf3"
        elif self._listening_requested:
            text = "Listening paused"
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

    def closeEvent(self, event: QCloseEvent) -> None:
        self.audio_manager.shutdown()
        super().closeEvent(event)
