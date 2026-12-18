"""Phase 1 desktop interface for audio-device selection."""

import sounddevice as sd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from audio.devices import AudioDevice, AudioDevices, query_audio_devices
from config import (
    DEFAULT_LANGUAGE,
    DEFAULT_RESPONSE_STYLE,
    LANGUAGES,
    RESPONSE_STYLES,
)


class MainWindow(QMainWindow):
    """Main window with live device discovery and a Phase 1 status demo."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ClassroomAI")
        self.setMinimumSize(520, 460)
        self._is_listening = False

        self.input_device_combo = QComboBox()
        self.input_device_combo.setObjectName("inputDeviceCombo")
        self.output_device_combo = QComboBox()
        self.output_device_combo.setObjectName("outputDeviceCombo")

        self.refresh_button = QPushButton("Refresh devices")
        self.refresh_button.clicked.connect(self.refresh_audio_devices)
        self.listen_button = QPushButton("Start listening")
        self.listen_button.setObjectName("listenButton")
        self.listen_button.clicked.connect(self._toggle_listening)

        self.status_label = QLabel("Stopped")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet(
            "QLabel { color: #667085; background: #f2f4f7; "
            "border-radius: 12px; padding: 6px 12px; font-weight: 600; }"
        )

        self.device_error_label = QLabel()
        self.device_error_label.setObjectName("deviceErrorLabel")
        self.device_error_label.setWordWrap(True)
        self.device_error_label.setStyleSheet("color: #b42318;")

        self.language_combo = QComboBox()
        self.language_combo.addItems(LANGUAGES)
        self.language_combo.setCurrentText(DEFAULT_LANGUAGE)
        self.language_combo.setObjectName("languageCombo")

        self.response_style_combo = QComboBox()
        self.response_style_combo.addItems(RESPONSE_STYLES)
        self.response_style_combo.setCurrentText(DEFAULT_RESPONSE_STYLE)
        self.response_style_combo.setObjectName("responseStyleCombo")

        self._build_layout()
        self.refresh_audio_devices()

    def _build_layout(self) -> None:
        central_widget = QWidget()
        root_layout = QVBoxLayout(central_widget)
        root_layout.setContentsMargins(28, 24, 28, 24)
        root_layout.setSpacing(18)

        title = QLabel("ClassroomAI")
        title.setStyleSheet("font-size: 24px; font-weight: 700; color: #101828;")
        subtitle = QLabel("Phase 1 · Audio device setup")
        subtitle.setStyleSheet("color: #667085;")

        header_layout = QHBoxLayout()
        header_layout.addWidget(title)
        header_layout.addStretch()
        header_layout.addWidget(self.status_label)

        audio_group = QGroupBox("Audio devices")
        audio_form = QFormLayout(audio_group)
        audio_form.setSpacing(12)
        audio_form.addRow("Input device", self.input_device_combo)
        audio_form.addRow("Output device", self.output_device_combo)

        refresh_layout = QHBoxLayout()
        refresh_layout.addStretch()
        refresh_layout.addWidget(self.refresh_button)
        audio_form.addRow("", refresh_layout)
        audio_form.addRow("", self.device_error_label)

        settings_group = QGroupBox("Basic settings")
        settings_form = QFormLayout(settings_group)
        settings_form.setSpacing(12)
        settings_form.addRow("Language", self.language_combo)
        settings_form.addRow("Response style", self.response_style_combo)

        phase_note = QLabel(
            "Phase 1 tests the interface and device selection only. "
            "No audio is captured or played yet."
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
            "QPushButton { border: 1px solid #d0d5dd; border-radius: 6px; "
            "background: #ffffff; }"
            "QPushButton:hover { background: #f2f4f7; }"
            "QPushButton:disabled { color: #98a2b3; background: #f2f4f7; }"
            "#listenButton { color: white; background: #175cd3; "
            "border-color: #175cd3; font-weight: 600; }"
            "#listenButton:hover { background: #1849a9; }"
        )

    def refresh_audio_devices(self) -> None:
        """Refresh device choices and retain current selections when possible."""
        selected_input = self.input_device_combo.currentData()
        selected_output = self.output_device_combo.currentData()

        try:
            devices = query_audio_devices()
        except sd.PortAudioError as error:
            self._show_device_error(f"Could not query audio devices: {error}")
            self._populate_combo(self.input_device_combo, (), None, "Device query failed")
            self._populate_combo(self.output_device_combo, (), None, "Device query failed")
            self.listen_button.setEnabled(False)
            return

        self.device_error_label.clear()
        self._populate_combo(
            self.input_device_combo,
            devices.inputs,
            self._preferred_device(selected_input, devices.default_input, devices.inputs),
            "No input devices found",
        )
        self._populate_combo(
            self.output_device_combo,
            devices.outputs,
            self._preferred_device(selected_output, devices.default_output, devices.outputs),
            "No output devices found",
        )
        self.listen_button.setEnabled(bool(devices.inputs))

    def _preferred_device(
        self,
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

    def _show_device_error(self, message: str) -> None:
        self.device_error_label.setText(message)

    def _toggle_listening(self) -> None:
        self._is_listening = not self._is_listening
        if self._is_listening:
            self.status_label.setText("Listening · UI demo")
            self.status_label.setStyleSheet(
                "QLabel { color: #027a48; background: #ecfdf3; "
                "border-radius: 12px; padding: 6px 12px; font-weight: 600; }"
            )
            self.listen_button.setText("Stop listening")
        else:
            self.status_label.setText("Stopped")
            self.status_label.setStyleSheet(
                "QLabel { color: #667085; background: #f2f4f7; "
                "border-radius: 12px; padding: 6px 12px; font-weight: 600; }"
            )
            self.listen_button.setText("Start listening")
