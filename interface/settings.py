"""Persistent user settings for the ClassroomAI interface."""

from __future__ import annotations

from PySide6.QtCore import QSettings

PDF_CONTEXT_ENABLED_KEY = "assistant/pdf_context/enabled"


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
