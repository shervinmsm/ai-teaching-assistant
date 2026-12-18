"""Local, rolling lecture transcription with Faster-Whisper."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from queue import Empty, Full, Queue
import os
import re
from threading import Event, Lock, Thread
from time import time
from typing import Protocol
import unicodedata

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

SAMPLE_WINDOW_SECONDS = 5
MAX_TRANSCRIPT_AGE = timedelta(minutes=30)
MAX_TRANSCRIPT_SEGMENTS = 2_000
MAX_UI_EVENTS = 2_048
SILENCE_RMS_THRESHOLD = 0.003
MODEL_SIZE = "small"


@dataclass(frozen=True)
class TranscriptSegment:
    """A recognized speech segment with its capture-time timestamp."""

    timestamp: datetime
    language: str
    text: str


class _WhisperSegment(Protocol):
    start: float
    text: str


class _WhisperInfo(Protocol):
    language: str


class _WhisperModel(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None,
        beam_size: int,
        vad_filter: bool,
        vad_parameters: dict[str, int],
        condition_on_previous_text: bool,
    ) -> tuple[Iterable[_WhisperSegment], _WhisperInfo]: ...


class _AudioSource(Protocol):
    def get_timestamped_capture_chunk(
        self,
        timeout: float = 0.0,
    ) -> tuple[np.ndarray, float] | None: ...


def _create_whisper_model() -> _WhisperModel:
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError(
            "Faster-Whisper is unavailable. Install the project requirements with "
            "'.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
        ) from error

    cpu_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
    return WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )


def _normalized_words(text: str) -> list[str]:
    words = []
    for token in text.split():
        normalized = unicodedata.normalize("NFKC", token).casefold()
        normalized = re.sub(r"\W+", "", normalized, flags=re.UNICODE)
        if normalized:
            words.append(normalized)
    return words


class TranscriptBuffer:
    """Thread-safe transcript history bounded by age and segment count."""

    def __init__(
        self,
        max_age: timedelta = MAX_TRANSCRIPT_AGE,
        max_segments: int = MAX_TRANSCRIPT_SEGMENTS,
    ) -> None:
        self._max_age = max_age
        self._segments: deque[TranscriptSegment] = deque(maxlen=max_segments)
        self._lock = Lock()

    def add(self, segment: TranscriptSegment) -> TranscriptSegment | None:
        text = segment.text.strip()
        if not text:
            return None

        with self._lock:
            self._discard_expired(segment.timestamp)
            if self._segments:
                previous = self._segments[-1]
                previous_words = _normalized_words(previous.text)
                current_words = _normalized_words(text)
                if previous_words == current_words:
                    return None

                overlap = min(8, len(previous_words), len(current_words))
                while overlap >= 2:
                    if previous_words[-overlap:] == current_words[:overlap]:
                        text = " ".join(text.split()[overlap:]).lstrip(" ,.;:!?،؛؟")
                        if not text:
                            return None
                        break
                    overlap -= 1

            cleaned_segment = TranscriptSegment(
                timestamp=segment.timestamp,
                language=segment.language,
                text=text,
            )
            self._segments.append(cleaned_segment)
            return cleaned_segment

    def clear(self) -> None:
        with self._lock:
            self._segments.clear()

    def recent(self, now: datetime | None = None) -> tuple[TranscriptSegment, ...]:
        current_time = now or datetime.now(timezone.utc)
        with self._lock:
            self._discard_expired(current_time)
            return tuple(self._segments)

    def formatted(self) -> str:
        return "\n".join(
            f"[{segment.timestamp.astimezone().strftime('%H:%M:%S')}] "
            f"{segment.language}: {segment.text}"
            for segment in self.recent()
        )

    def _discard_expired(self, reference_time: datetime) -> None:
        cutoff = reference_time - self._max_age
        while self._segments and self._segments[0].timestamp < cutoff:
            self._segments.popleft()


class TranscriptionService(QObject):
    """Keep model work on a worker thread and expose a bounded lecture history."""

    status_changed = Signal(str, str)
    language_changed = Signal(str)
    segment_ready = Signal(object)
    model_ready = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        audio_source: _AudioSource,
        model_factory: Callable[[], _WhisperModel] = _create_whisper_model,
    ) -> None:
        super().__init__()
        self._audio_source = audio_source
        self._model_factory = model_factory
        self._transcript = TranscriptBuffer()
        self._state_lock = Lock()
        self._generation = 0
        self._sample_rate = 0
        self._capture_started_at = 0.0
        self._capture_active = False
        self._prepare_requested = False
        self._shutdown = Event()
        self._wake = Event()
        self._event_overflow = Event()
        self._events: Queue[tuple[str, tuple[object, ...]]] = Queue(
            maxsize=MAX_UI_EVENTS
        )

        self._dispatch_timer = QTimer(self)
        self._dispatch_timer.setInterval(40)
        self._dispatch_timer.timeout.connect(self._dispatch_events)
        self._dispatch_timer.start()

        self._thread = Thread(
            target=self._run,
            name="ClassroomAI-Transcription",
            daemon=True,
        )
        self._thread.start()

    def prepare(self) -> None:
        """Load the speech model asynchronously, reusing it for later sessions."""
        with self._state_lock:
            self._prepare_requested = True
        self._post_event(
            "status",
            "Processing",
            "Loading the local speech model. The first start may download it.",
        )
        self._wake.set()

    def start_capture(self, sample_rate: int) -> None:
        if sample_rate <= 0:
            self._fail("The selected microphone returned an invalid sample rate.")
            return
        with self._state_lock:
            self._generation += 1
            self._sample_rate = sample_rate
            self._capture_started_at = time()
            self._capture_active = True
        self._post_event("status", "Listening", "Waiting for classroom speech.")
        self._wake.set()

    def pause_capture(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._post_event("status", "Listening", "Microphone capture is paused.")
        self._wake.set()

    def stop_capture(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._post_event("status", "Stopped", "Transcription stopped.")
        self._wake.set()

    def clear_transcript(self) -> None:
        self._transcript.clear()
        with self._state_lock:
            self._generation += 1
            if self._capture_active:
                self._capture_started_at = time()
        self._post_event("transcript_cleared")
        self._wake.set()

    def get_recent_transcript(self) -> tuple[TranscriptSegment, ...]:
        """Return recent segments for future contextual-answer components."""
        return self._transcript.recent()

    def get_recent_transcript_text(self) -> str:
        """Return recent lecture content with timestamps and language labels."""
        return self._transcript.formatted()

    def shutdown(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._shutdown.set()
        self._wake.set()
        self._dispatch_timer.stop()

    def _post_event(self, name: str, *arguments: object) -> None:
        try:
            self._events.put_nowait((name, arguments))
        except Full:
            self._event_overflow.set()

    def _dispatch_events(self) -> None:
        while True:
            try:
                name, arguments = self._events.get_nowait()
            except Empty:
                break

            if name == "status":
                self.status_changed.emit(*arguments)
            elif name == "language":
                self.language_changed.emit(*arguments)
            elif name == "segment":
                self.segment_ready.emit(*arguments)
            elif name == "model_ready":
                self.model_ready.emit()
            elif name == "error":
                self.error_occurred.emit(*arguments)
            elif name == "transcript_cleared":
                self.segment_ready.emit(None)

        if self._event_overflow.is_set():
            self._event_overflow.clear()
            self.error_occurred.emit(
                "Transcription updates could not be displayed because the UI "
                "event queue filled."
            )

    def _run(self) -> None:
        model: _WhisperModel | None = None
        active_generation = -1
        audio_buffer = np.empty(0, dtype=np.float32)
        buffer_started_at = 0.0

        while not self._shutdown.is_set():
            with self._state_lock:
                should_prepare = self._prepare_requested and model is None
                if should_prepare:
                    self._prepare_requested = False

            if should_prepare:
                try:
                    model = self._model_factory()
                except Exception as error:
                    message = (
                        f"Could not load the local speech model: {error} "
                        "Check internet access for the first model download and "
                        "ensure sufficient free disk space."
                    )
                    self._fail(message)
                    continue
                with self._state_lock:
                    self._prepare_requested = False
                self._post_event("model_ready")

            with self._state_lock:
                capture_active = self._capture_active
                generation = self._generation
                sample_rate = self._sample_rate

            if not capture_active or model is None:
                active_generation = -1
                audio_buffer = np.empty(0, dtype=np.float32)
                self._wake.wait(0.1)
                self._wake.clear()
                continue

            if generation != active_generation:
                active_generation = generation
                audio_buffer = np.empty(0, dtype=np.float32)

            captured_chunk = self._audio_source.get_timestamped_capture_chunk(
                timeout=0.1
            )
            if captured_chunk is None:
                continue

            samples, captured_at = captured_chunk
            if samples.size == 0:
                continue
            with self._state_lock:
                capture_active = self._capture_active
                current_generation = self._generation
                sample_rate = self._sample_rate
                capture_started_at = self._capture_started_at
            if not capture_active or captured_at < capture_started_at:
                continue
            if current_generation != generation:
                generation = current_generation
                active_generation = current_generation
                audio_buffer = np.empty(0, dtype=np.float32)
            elif audio_buffer.size:
                expected_chunk_time = (
                    buffer_started_at + audio_buffer.size / sample_rate
                )
                if captured_at - expected_chunk_time > 0.25:
                    audio_buffer = np.empty(0, dtype=np.float32)
            if audio_buffer.size == 0:
                buffer_started_at = captured_at
            audio_buffer = np.concatenate((audio_buffer, samples))
            window_frames = sample_rate * SAMPLE_WINDOW_SECONDS
            if audio_buffer.size < window_frames:
                continue

            audio_window = np.ascontiguousarray(audio_buffer[:window_frames])
            audio_buffer = audio_buffer[window_frames:]
            window_started_at = buffer_started_at
            buffer_started_at += SAMPLE_WINDOW_SECONDS

            with self._state_lock:
                still_current = (
                    self._capture_active and self._generation == generation
                )
            if not still_current:
                continue

            if float(np.sqrt(np.mean(np.square(audio_window)))) < SILENCE_RMS_THRESHOLD:
                self._post_event(
                    "status",
                    "Listening",
                    "Waiting for classroom speech.",
                )
                continue

            self._post_event("status", "Processing", "Transcribing audio locally.")
            try:
                segments, info = model.transcribe(
                    audio_window,
                    language=None,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                )
                recognized_segments = tuple(segments)
            except Exception as error:
                self._fail(f"Speech transcription failed: {error}")
                continue

            with self._state_lock:
                still_current = (
                    self._capture_active and self._generation == generation
                )
                if still_current:
                    language = self._language_name(info.language)
                    self._post_event("language", language)
                    for segment in recognized_segments:
                        text = segment.text.strip()
                        if not text:
                            continue
                        timestamp = datetime.fromtimestamp(
                            window_started_at + max(0.0, segment.start),
                            tz=timezone.utc,
                        )
                        transcript_segment = self._transcript.add(
                            TranscriptSegment(
                                timestamp=timestamp,
                                language=language,
                                text=text,
                            )
                        )
                        if transcript_segment is not None:
                            self._post_event("segment", transcript_segment)
                    self._post_event("status", "Listening", "Listening for speech.")

    @staticmethod
    def _language_name(language_code: str) -> str:
        known_languages = {
            "en": "English",
            "fa": "Persian (فارسی)",
        }
        return known_languages.get(language_code, language_code.upper())

    def _fail(self, message: str) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
            self._prepare_requested = False
        self._post_event("error", message)
        self._post_event("status", "Error", message)
        self._wake.set()
