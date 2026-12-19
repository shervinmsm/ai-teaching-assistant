"""Persistent user settings for the ClassroomAI interface."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSettings

from config import (
    DEFAULT_GEMINI_TTS_VOICE,
    DEFAULT_LANGUAGE,
    DEFAULT_QUESTION_SILENCE_TIMEOUT_SECONDS,
    DEFAULT_RESPONSE_STYLE,
)

PDF_CONTEXT_ENABLED_KEY = "assistant/pdf_context/enabled"
INPUT_DEVICE_INDEX_KEY = "audio/input_device_index"
OUTPUT_DEVICE_INDEX_KEY = "audio/output_device_index"
DIAGNOSTICS_ENABLED_KEY = "diagnostics/enabled"
WAKE_WORD_ENABLED_KEY = "voice/wake_word/enabled"
QUESTION_SILENCE_TIMEOUT_KEY = "voice/question_silence_timeout_seconds"
TTS_VOICE_KEY = "voice/tts/voice"
TTS_SPEED_KEY = "voice/tts/speed"
TTS_VOLUME_KEY = "voice/tts/volume"
VOICE_INTERRUPTION_ENABLED_KEY = "voice/manual_interruption/enabled"
LANGUAGE_KEY = "assistant/language"
RESPONSE_STYLE_KEY = "assistant/response_style"
APPLICATION_SETTINGS_KEYS = {
    "input_device_index": INPUT_DEVICE_INDEX_KEY,
    "output_device_index": OUTPUT_DEVICE_INDEX_KEY,
    "diagnostics_enabled": DIAGNOSTICS_ENABLED_KEY,
    "wake_word_enabled": WAKE_WORD_ENABLED_KEY,
    "question_silence_timeout_seconds": QUESTION_SILENCE_TIMEOUT_KEY,
    "tts_voice": TTS_VOICE_KEY,
    "tts_speed": TTS_SPEED_KEY,
    "tts_volume": TTS_VOLUME_KEY,
    "voice_interruption_enabled": VOICE_INTERRUPTION_ENABLED_KEY,
    "language": LANGUAGE_KEY,
    "response_style": RESPONSE_STYLE_KEY,
}


@dataclass(frozen=True)
class ApplicationSettings:
    input_device_index: int | None = None
    output_device_index: int | None = None
    diagnostics_enabled: bool = True
    wake_word_enabled: bool = True
    question_silence_timeout_seconds: float = (
        DEFAULT_QUESTION_SILENCE_TIMEOUT_SECONDS
    )
    tts_voice: str = DEFAULT_GEMINI_TTS_VOICE
    tts_speed: float = 1.0
    tts_volume: int = 80
    voice_interruption_enabled: bool = True
    language: str = DEFAULT_LANGUAGE
    response_style: str = DEFAULT_RESPONSE_STYLE


def load_pdf_context_enabled() -> bool:
    settings = QSettings("ClassroomAI", "ClassroomAI")
    return bool(
        settings.value(PDF_CONTEXT_ENABLED_KEY, True, type=bool)
    )


def save_pdf_context_enabled(enabled: bool) -> None:
    settings = QSettings("ClassroomAI", "ClassroomAI")
    settings.setValue(PDF_CONTEXT_ENABLED_KEY, enabled)
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise RuntimeError(
            "Could not save the PDF context setting to the current "
            "Windows user profile."
        )


def load_application_settings() -> ApplicationSettings:
    settings = QSettings("ClassroomAI", "ClassroomAI")
    input_device = settings.value(INPUT_DEVICE_INDEX_KEY, None)
    output_device = settings.value(OUTPUT_DEVICE_INDEX_KEY, None)
    return ApplicationSettings(
        input_device_index=_optional_int(input_device),
        output_device_index=_optional_int(output_device),
        diagnostics_enabled=bool(
            settings.value(DIAGNOSTICS_ENABLED_KEY, True, type=bool)
        ),
        wake_word_enabled=bool(
            settings.value(WAKE_WORD_ENABLED_KEY, True, type=bool)
        ),
        question_silence_timeout_seconds=float(
            settings.value(
                QUESTION_SILENCE_TIMEOUT_KEY,
                DEFAULT_QUESTION_SILENCE_TIMEOUT_SECONDS,
                type=float,
            )
        ),
        tts_voice=str(
            settings.value(TTS_VOICE_KEY, DEFAULT_GEMINI_TTS_VOICE, type=str)
        ),
        tts_speed=float(settings.value(TTS_SPEED_KEY, 1.0, type=float)),
        tts_volume=int(settings.value(TTS_VOLUME_KEY, 80, type=int)),
        voice_interruption_enabled=bool(
            settings.value(
                VOICE_INTERRUPTION_ENABLED_KEY,
                True,
                type=bool,
            )
        ),
        language=str(settings.value(LANGUAGE_KEY, DEFAULT_LANGUAGE, type=str)),
        response_style=str(
            settings.value(
                RESPONSE_STYLE_KEY,
                DEFAULT_RESPONSE_STYLE,
                type=str,
            )
        ),
    )


def save_application_settings(settings_to_save: ApplicationSettings) -> None:
    settings = QSettings("ClassroomAI", "ClassroomAI")
    settings.setValue(INPUT_DEVICE_INDEX_KEY, settings_to_save.input_device_index)
    settings.setValue(
        OUTPUT_DEVICE_INDEX_KEY,
        settings_to_save.output_device_index,
    )
    settings.setValue(
        DIAGNOSTICS_ENABLED_KEY,
        settings_to_save.diagnostics_enabled,
    )
    settings.setValue(WAKE_WORD_ENABLED_KEY, settings_to_save.wake_word_enabled)
    settings.setValue(
        QUESTION_SILENCE_TIMEOUT_KEY,
        settings_to_save.question_silence_timeout_seconds,
    )
    settings.setValue(TTS_VOICE_KEY, settings_to_save.tts_voice)
    settings.setValue(TTS_SPEED_KEY, settings_to_save.tts_speed)
    settings.setValue(TTS_VOLUME_KEY, settings_to_save.tts_volume)
    settings.setValue(
        VOICE_INTERRUPTION_ENABLED_KEY,
        settings_to_save.voice_interruption_enabled,
    )
    settings.setValue(LANGUAGE_KEY, settings_to_save.language)
    settings.setValue(RESPONSE_STYLE_KEY, settings_to_save.response_style)
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise RuntimeError(
            "Could not save application settings to the current "
            "Windows user profile."
        )


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
