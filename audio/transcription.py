"""Streaming Gemini transcription and bounded lecture context."""

from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import gcd
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Event, Lock, Thread
from time import monotonic, time
from typing import Any, Protocol
import unicodedata

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from scipy.signal import resample_poly

from networking.gemini_proxy import (
    ProxyConfigurationError,
    create_gemini_client,
    gemini_live_connect,
)
from diagnostics.performance import PerformanceDiagnostics

GEMINI_MODEL = "gemini-transcribe-live-1"
GEMINI_API_VERSION = "v1beta"
GEMINI_SAMPLE_RATE = 16_000
AUDIO_BATCH_FRAMES = 2_048
QUESTION_BATCH_FRAMES = GEMINI_SAMPLE_RATE
QUESTION_TRANSCRIPTION_TIMEOUT_SECONDS = 20.0
MAX_QUESTION_AUDIO_SECONDS = 35.0
LIVE_SESSION_SECONDS = 9 * 60 + 30
MAX_TRANSCRIPT_AGE = timedelta(minutes=30)
MAX_TRANSCRIPT_SEGMENTS = 2_000
MAX_UI_EVENTS = 2_048
ESTIMATED_COST_PER_AUDIO_MINUTE = 0.0064
RETRY_INITIAL_SECONDS = 1.0
RETRY_MAX_SECONDS = 30.0
NETWORK_ERROR_MARKERS = (
    "TIMEOUT",
    "CONNECTION",
    "CONNECTERROR",
    "NETWORK",
    "PROTOCOL",
)


@dataclass(frozen=True)
class TranscriptSegment:
    """A recognized speech segment with its receipt-time timestamp."""

    timestamp: datetime
    language: str
    text: str


class _LiveSession(Protocol):
    async def send_realtime_input(
        self,
        *,
        audio: object | None = None,
        audio_stream_end: bool | None = None,
    ) -> object: ...

    def receive(self) -> AsyncIterator[object]: ...


@dataclass(frozen=True)
class _GeminiRuntime:
    client: Any
    types: Any


class _MissingApiKeyError(RuntimeError):
    """Raised when the app cannot find the user-configured Gemini key."""


class _MissingGeminiDependenciesError(RuntimeError):
    """Raised when the official Gemini SDK or dotenv dependency is unavailable."""


class _NoQuestionSpeechError(RuntimeError):
    """Raised when Gemini cannot find recognizable speech in a question recording."""


class _AudioSource(Protocol):
    def get_timestamped_capture_chunk(
        self,
        timeout: float = 0.0,
    ) -> tuple[np.ndarray, float] | None: ...


def _create_gemini_runtime() -> _GeminiRuntime:
    try:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise _MissingGeminiDependenciesError(
            "Gemini dependencies are missing. Run "
            "'.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
        ) from error

    env_file = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_file, override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise _MissingApiKeyError(
            "GEMINI_API_KEY is missing. Add it to the project .env file and restart."
        )

    try:
        client = create_gemini_client(
            genai,
            api_key.strip(),
            types,
            api_version=GEMINI_API_VERSION,
        )
    except ProxyConfigurationError:
        raise
    return _GeminiRuntime(client=client, types=types)


def _normalized_word_tokens(text: str) -> list[tuple[str, int, int]]:
    words = []
    for match in re.finditer(r"\S+", text):
        normalized = unicodedata.normalize("NFKC", match.group()).casefold()
        normalized = re.sub(r"\W+", "", normalized, flags=re.UNICODE)
        if normalized:
            words.append((normalized, match.start(), match.end()))
    return words


def detect_transcript_language(text: str) -> str:
    """Label transcript text by script, including mixed English/Persian."""
    persian_characters = sum(
        1
        for character in text
        if "\u0600" <= character <= "\u06ff"
        or "\u0750" <= character <= "\u077f"
        or "\u08a0" <= character <= "\u08ff"
    )
    english_characters = sum(
        1 for character in text if character.isascii() and character.isalpha()
    )
    if persian_characters and english_characters:
        return "Mixed (فارسی + English)"
    if persian_characters:
        return "Persian (فارسی)"
    if english_characters:
        return "English"
    return "Undetermined"


def _is_network_error(error: Exception) -> bool:
    if isinstance(error, (TimeoutError, ConnectionError, OSError, asyncio.TimeoutError)):
        return True
    exception_name = type(error).__name__.upper()
    return any(marker in exception_name for marker in NETWORK_ERROR_MARKERS)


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
                previous_words = _normalized_word_tokens(previous.text)
                current_words = _normalized_word_tokens(text)
                if [word[0] for word in previous_words] == [
                    word[0] for word in current_words
                ]:
                    return None

                overlap = min(8, len(previous_words), len(current_words))
                while overlap >= 2:
                    if (
                        [word[0] for word in previous_words[-overlap:]]
                        == [word[0] for word in current_words[:overlap]]
                    ):
                        text = text[current_words[overlap - 1][2] :].lstrip(
                            " ,.;:!?،؛؟"
                        )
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
    """Stream selected microphone audio to the Gemini Live transcription API."""

    status_changed = Signal(str, str)
    language_changed = Signal(str)
    segment_ready = Signal(object)
    model_ready = Signal()
    usage_changed = Signal(str)
    question_transcribed = Signal(str, int)
    question_error = Signal(str, int)
    error_occurred = Signal(str)

    def __init__(
        self,
        audio_source: _AudioSource,
        client_factory: Callable[[], _GeminiRuntime] = _create_gemini_runtime,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        super().__init__()
        self._audio_source = audio_source
        self._client_factory = client_factory
        self._diagnostics = diagnostics
        self._transcript = TranscriptBuffer()
        self._state_lock = Lock()
        self._metrics_lock = Lock()
        self._loop_lock = Lock()
        self._generation = 0
        self._sample_rate = 0
        self._capture_started_at = 0.0
        self._capture_active = False
        self._prepare_requested = False
        self._runtime_ready = False
        self._shutdown = Event()
        self._events: Queue[tuple[str, tuple[object, ...]]] = Queue(
            maxsize=MAX_UI_EVENTS
        )
        self._event_overflow = Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._control_event: asyncio.Event | None = None
        self._session_task: asyncio.Task[bool] | None = None
        self._audio_seconds_sent = 0.0
        self._latest_latency_seconds: float | None = None
        self._latest_reported_tokens: int | None = None
        self._last_audio_sent_at = 0.0
        self._pending_transcription_batches = 0
        self._last_sent_capture_at = 0.0

        self._dispatch_timer = QTimer(self)
        self._dispatch_timer.setInterval(40)
        self._dispatch_timer.timeout.connect(self._dispatch_events)
        self._dispatch_timer.start()

        self._thread = Thread(
            target=self._run,
            name="ClassroomAI-GeminiTranscription",
            daemon=True,
        )
        self._thread.start()
        self._question_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ClassroomAI-QuestionTranscription",
        )
        self._question_generation = 0
        self._question_lock = Lock()
        self._question_future: Future[str] | None = None
        self._question_loop: asyncio.AbstractEventLoop | None = None
        self._question_task: asyncio.Task[str] | None = None
        self._question_runtime: _GeminiRuntime | None = None

    def prepare(self) -> None:
        """Load the Gemini client asynchronously before opening the microphone."""
        with self._state_lock:
            runtime_ready = self._runtime_ready
            if not runtime_ready:
                self._prepare_requested = True
        if runtime_ready:
            self._post_event("status", "Processing", "Gemini Live is ready.")
            self._post_event("model_ready")
            return
        self._post_event(
            "status",
            "Processing",
            "Preparing Gemini Live transcription. Microphone audio is sent to Google.",
        )
        self._wake_loop()

    def start_capture(self, sample_rate: int) -> None:
        if sample_rate <= 0:
            self._fail("The selected microphone returned an invalid sample rate.")
            return
        with self._state_lock:
            self._generation += 1
            self._sample_rate = sample_rate
            self._capture_started_at = time()
            self._capture_active = True
        self._post_event("status", "Processing", "Connecting to Gemini Live.")
        self._wake_loop()

    def pause_capture(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._post_event("status", "Listening", "Microphone capture is paused.")
        self._wake_loop(cancel_session=True)

    def stop_capture(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._post_event("status", "Stopped", "Transcription stopped.")
        self._wake_loop(cancel_session=True)

    def clear_transcript(self) -> None:
        self._transcript.clear()
        with self._state_lock:
            self._generation += 1
            if self._capture_active:
                self._capture_started_at = time()
        self._post_event("transcript_cleared")
        self._wake_loop(cancel_session=True)

    def get_recent_transcript(self) -> tuple[TranscriptSegment, ...]:
        """Return recent finalized segments for future contextual-answer work."""
        return self._transcript.recent()

    def get_recent_transcript_text(self) -> str:
        """Return recent lecture text with timestamps and language labels."""
        return self._transcript.formatted()

    def transcribe_question(
        self,
        samples: np.ndarray,
        sample_rate: int,
        turn_id: int = -1,
    ) -> bool:
        """Transcribe one VAD-delimited question with the existing Gemini Live model."""
        audio = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        if sample_rate <= 0 or audio.size == 0:
            self.question_error.emit("No question audio was captured.", turn_id)
            return False
        if audio.size > sample_rate * MAX_QUESTION_AUDIO_SECONDS:
            self.question_error.emit(
                f"Question audio cannot exceed {MAX_QUESTION_AUDIO_SECONDS:g} seconds.",
                turn_id,
            )
            return False
        with self._question_lock:
            if self._shutdown.is_set():
                self.question_error.emit("Transcription is shutting down.", turn_id)
                return False
            self._question_generation += 1
            generation = self._question_generation

        try:
            future = self._question_executor.submit(
                self._transcribe_question_sync,
                audio,
                sample_rate,
                generation,
            )
        except RuntimeError as error:
            self.question_error.emit(
                f"Could not start question transcription: {error}",
                turn_id,
            )
            return False
        with self._question_lock:
            accepted = generation == self._question_generation
            if accepted:
                self._question_future = future
        if not accepted:
            future.cancel()
        future.add_done_callback(
            lambda completed: self._complete_question_transcription(
                completed,
                generation,
                turn_id,
            )
        )
        return True

    def cancel_question_transcription(self) -> None:
        with self._question_lock:
            self._question_generation += 1
            future = self._question_future
            loop = self._question_loop
            task = self._question_task
            self._question_future = None
        if future is not None:
            future.cancel()
        if loop is not None and task is not None and not task.done():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:
                pass

    def shutdown(self) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
        self._shutdown.set()
        self.cancel_question_transcription()
        self._question_executor.submit(self._close_question_runtime_sync)
        self._question_executor.shutdown(wait=False)
        self._wake_loop(cancel_session=True)
        self._dispatch_timer.stop()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                self.error_occurred.emit(
                    "Gemini transcription worker did not stop cleanly."
                )

    def _wake_loop(self, cancel_session: bool = False) -> None:
        with self._loop_lock:
            loop = self._loop
        if loop is None or not loop.is_running():
            return

        def wake() -> None:
            if self._control_event is not None:
                self._control_event.set()
            task = self._session_task
            if cancel_session and task is not None and not task.done():
                task.cancel()

        try:
            loop.call_soon_threadsafe(wake)
        except RuntimeError:
            if not self._shutdown.is_set():
                self._post_event("error", "Gemini event loop is not available.")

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
            elif name == "usage":
                self.usage_changed.emit(*arguments)
            elif name == "error":
                self.error_occurred.emit(*arguments)
            elif name == "transcript_cleared":
                self.segment_ready.emit(None)
            elif name == "question_transcribed":
                self.question_transcribed.emit(*arguments)
            elif name == "question_error":
                self.question_error.emit(*arguments)

        if self._event_overflow.is_set():
            self._event_overflow.clear()
            self.error_occurred.emit(
                "Gemini transcription updates could not be displayed because "
                "the UI event queue filled."
            )

    def _complete_question_transcription(
        self,
        future: Future[str],
        generation: int,
        turn_id: int,
    ) -> None:
        if future.cancelled():
            return
        try:
            text = future.result()
            event_name = "question_transcribed"
            arguments: tuple[object, ...] = (text, turn_id)
        except asyncio.CancelledError:
            return
        except _NoQuestionSpeechError as error:
            event_name = "question_error"
            arguments = (str(error), turn_id)
        except Exception as error:
            event_name = "question_error"
            arguments = (self._describe_api_error(error), turn_id)
        if event_name == "question_error" and self._diagnostics is not None:
            self._diagnostics.increment("transcription_failures")
        with self._question_lock:
            if (
                generation != self._question_generation
                or self._shutdown.is_set()
            ):
                return
            self._question_future = None
        self._post_event(event_name, *arguments)

    def _transcribe_question_sync(
        self,
        samples: np.ndarray,
        sample_rate: int,
        generation: int | None = None,
    ) -> str:
        request_started = monotonic()

        async def transcribe() -> str:
            task = asyncio.current_task()
            loop = asyncio.get_running_loop()
            if generation is not None:
                with self._question_lock:
                    if generation != self._question_generation:
                        raise asyncio.CancelledError
                    self._question_loop = loop
                    self._question_task = task
            try:
                return await self._transcribe_question_async(
                    samples,
                    sample_rate,
                    request_started,
                )
            finally:
                if generation is not None:
                    with self._question_lock:
                        if self._question_task is task:
                            self._question_loop = None
                            self._question_task = None

        try:
            return asyncio.run(transcribe())
        finally:
            if self._diagnostics is not None:
                duration_ms = (monotonic() - request_started) * 1_000
                self._diagnostics.record_gemini_request(
                    duration_ms,
                    operation="transcription",
                )
                self._diagnostics.record(
                    "gemini_question_request_ms",
                    duration_ms,
                )

    async def _transcribe_question_async(
        self,
        samples: np.ndarray,
        sample_rate: int,
        request_started: float,
    ) -> str:
        runtime = await self._get_question_runtime()
        config = runtime.types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=runtime.types.AudioTranscriptionConfig(
                language_codes=[],
                mode="VERBATIM",
            ),
        )
        connect_started = monotonic()
        async with gemini_live_connect(
            runtime.client,
            model=GEMINI_MODEL,
            config=config,
        ) as session:
            if self._diagnostics is not None:
                self._diagnostics.record(
                    "gemini_question_session_connect_ms",
                    (monotonic() - connect_started) * 1_000,
                )
            responses: asyncio.Queue[str | None] = asyncio.Queue()

            async def receive_question_text() -> None:
                first_result_recorded = False
                async for response in session.receive():
                    content = getattr(response, "server_content", None)
                    transcription = (
                        getattr(content, "input_transcription", None)
                        if content is not None
                        else None
                    )
                    text = str(getattr(transcription, "text", "") or "").strip()
                    if text:
                        if (
                            not first_result_recorded
                            and self._diagnostics is not None
                        ):
                            first_result_recorded = True
                            self._diagnostics.record(
                                "gemini_question_first_result_ms",
                                (monotonic() - request_started) * 1_000,
                            )
                        await responses.put(text)
                await responses.put(None)

            receiver = asyncio.create_task(receive_question_text())
            resample_started = monotonic()
            audio = self._resample_to_gemini_rate(samples, sample_rate)
            if self._diagnostics is not None:
                self._diagnostics.record(
                    "gemini_question_resample_ms",
                    (monotonic() - resample_started) * 1_000,
                )
            try:
                submission_started = monotonic()
                for start in range(0, audio.size, QUESTION_BATCH_FRAMES):
                    frames = audio[start : start + QUESTION_BATCH_FRAMES]
                    await session.send_realtime_input(
                        audio=runtime.types.Blob(
                            data=self._to_pcm16(frames),
                            mime_type=f"audio/pcm;rate={GEMINI_SAMPLE_RATE}",
                        )
                    )
                await session.send_realtime_input(audio_stream_end=True)
                if self._diagnostics is not None:
                    self._diagnostics.record(
                        "gemini_question_audio_submit_ms",
                        (monotonic() - submission_started) * 1_000,
                    )
                self._record_audio_sent(audio.size)

                transcript = TranscriptBuffer(max_age=timedelta(minutes=1))
                received_any = False
                deadline = asyncio.get_running_loop().time() + (
                    QUESTION_TRANSCRIPTION_TIMEOUT_SECONDS
                )
                while asyncio.get_running_loop().time() < deadline:
                    timeout = 1.5 if received_any else 8.0
                    try:
                        text = await asyncio.wait_for(
                            responses.get(),
                            timeout=min(
                                timeout,
                                max(
                                    0.01,
                                    deadline - asyncio.get_running_loop().time(),
                                ),
                            ),
                        )
                    except asyncio.TimeoutError:
                        if received_any:
                            break
                        if receiver.done():
                            break
                        continue
                    if text is None:
                        break
                    received_any = True
                    transcript.add(
                        TranscriptSegment(
                            timestamp=datetime.now(timezone.utc),
                            language=detect_transcript_language(text),
                            text=text,
                        )
                    )
                if not receiver.done():
                    receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
                result = " ".join(
                    segment.text for segment in transcript.recent()
                ).strip()
                if not result:
                    raise _NoQuestionSpeechError(
                        "No clear speech was recognized. Please try again."
                    )
                return result
            finally:
                if not receiver.done():
                    receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)

    async def _get_question_runtime(self) -> _GeminiRuntime:
        if self._question_runtime is not None:
            return self._question_runtime
        started = monotonic()
        runtime = await asyncio.to_thread(self._client_factory)
        if self._diagnostics is not None:
            self._diagnostics.record(
                "gemini_question_runtime_init_ms",
                (monotonic() - started) * 1_000,
            )
        self._question_runtime = runtime
        return runtime

    def _close_question_runtime_sync(self) -> None:
        runtime = self._question_runtime
        self._question_runtime = None
        if runtime is None:
            return
        try:
            asyncio.run(self._close_question_runtime(runtime))
        except Exception as error:
            self.error_occurred.emit(
                f"Could not close Gemini question transcription runtime: "
                f"{type(error).__name__}: {error}"
            )

    async def _close_question_runtime(
        self,
        runtime: _GeminiRuntime,
    ) -> None:
        try:
            await asyncio.to_thread(runtime.client.close)
        finally:
            await runtime.client.aio.aclose()

    def _run(self) -> None:
        try:
            asyncio.run(self._run_async())
        except Exception as error:
            self._fail(self._describe_api_error(error))
        finally:
            with self._loop_lock:
                self._loop = None

    async def _run_async(self) -> None:
        loop = asyncio.get_running_loop()
        with self._loop_lock:
            self._loop = loop
        self._control_event = asyncio.Event()
        runtime: _GeminiRuntime | None = None
        session_task: asyncio.Task[bool] | None = None
        session_generation = -1
        retry_delay = RETRY_INITIAL_SECONDS
        reconnecting = False

        try:
            while not self._shutdown.is_set():
                with self._state_lock:
                    should_prepare = self._prepare_requested and runtime is None
                    if should_prepare:
                        self._prepare_requested = False

                if should_prepare:
                    try:
                        runtime = await asyncio.to_thread(self._client_factory)
                    except Exception as error:
                        self._fail(self._describe_api_error(error))
                        continue
                    if self._shutdown.is_set():
                        break
                    with self._state_lock:
                        self._runtime_ready = True
                        self._prepare_requested = False
                    self._post_event("model_ready")

                with self._state_lock:
                    active = self._capture_active
                    generation = self._generation
                    sample_rate = self._sample_rate

                if active and runtime is not None and session_task is None:
                    if reconnecting:
                        await asyncio.to_thread(self._discard_queued_audio)
                    reconnecting = False
                    session_generation = generation
                    self._post_event(
                        "status",
                        "Processing",
                        "Connecting to Gemini Live transcription.",
                    )
                    session_task = asyncio.create_task(
                        self._run_live_session(
                            runtime,
                            generation,
                            sample_rate,
                        )
                    )
                    with self._loop_lock:
                        self._session_task = session_task

                if session_task is not None:
                    done, _ = await asyncio.wait({session_task}, timeout=0.1)
                    if not done:
                        continue
                    try:
                        rotated = session_task.result()
                        retry_delay = RETRY_INITIAL_SECONDS
                        with self._state_lock:
                            still_active = (
                                self._capture_active
                                and self._generation == session_generation
                            )
                        if still_active and rotated:
                            self._post_event(
                                "status",
                                "Processing",
                                "Refreshing the Gemini Live session.",
                            )
                        elif still_active:
                            raise ConnectionError(
                                "Gemini closed the transcription session."
                            )
                    except asyncio.CancelledError:
                        pass
                    except Exception as error:
                        with self._state_lock:
                            still_active = (
                                self._capture_active
                                and self._generation == session_generation
                            )
                        if (
                            still_active
                            and self._is_retryable(error)
                            and self._diagnostics is not None
                        ):
                            self._diagnostics.increment("transcription_failures")
                        if still_active and self._is_retryable(error):
                            description = self._describe_api_error(error)
                            self._post_event(
                                "status",
                                "Processing",
                                f"{description} Retrying in {retry_delay:g} seconds.",
                            )
                            reconnecting = True
                            await asyncio.to_thread(self._discard_queued_audio)
                            await self._wait_for_control(retry_delay)
                            retry_delay = min(retry_delay * 2, RETRY_MAX_SECONDS)
                        elif still_active:
                            self._fail(self._describe_api_error(error))
                    finally:
                        session_task = None
                        with self._loop_lock:
                            self._session_task = None
                    continue

                await self._wait_for_control(0.1)
        finally:
            if session_task is not None and not session_task.done():
                session_task.cancel()
                await asyncio.gather(session_task, return_exceptions=True)
            if runtime is not None:
                await asyncio.to_thread(runtime.client.close)
                await runtime.client.aio.aclose()

    async def _run_live_session(
        self,
        runtime: _GeminiRuntime,
        generation: int,
        sample_rate: int,
    ) -> bool:
        config = runtime.types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=runtime.types.AudioTranscriptionConfig(
                language_codes=[],
                mode="VERBATIM",
            ),
        )
        self._post_event(
            "status",
            "Processing",
            "Opening Gemini Live transcription session.",
        )
        async with gemini_live_connect(
            runtime.client,
            model=GEMINI_MODEL,
            config=config,
        ) as session:
            self._post_event("status", "Listening", "Streaming microphone audio to Gemini.")
            sender = asyncio.create_task(
                self._send_audio(session, generation, sample_rate, runtime.types)
            )
            receiver = asyncio.create_task(
                self._receive_transcripts(session, generation)
            )
            session_started_at = monotonic()
            try:
                while self._is_current(generation):
                    remaining = LIVE_SESSION_SECONDS - (
                        monotonic() - session_started_at
                    )
                    if remaining <= 0:
                        sender.cancel()
                        await asyncio.gather(sender, return_exceptions=True)
                        if self._is_current(generation):
                            await session.send_realtime_input(audio_stream_end=True)
                            await asyncio.sleep(0.75)
                            return True
                        return False

                    done, _ = await asyncio.wait(
                        {sender, receiver},
                        timeout=min(0.1, remaining),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        continue
                    if not self._is_current(generation):
                        return False
                    for task in done:
                        if task.cancelled():
                            continue
                        error = task.exception()
                        if error is not None:
                            raise error
                    raise ConnectionError(
                        "Gemini ended the live transcription stream."
                    )
            finally:
                for task in (sender, receiver):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(sender, receiver, return_exceptions=True)
            return False

    async def _send_audio(
        self,
        session: _LiveSession,
        generation: int,
        sample_rate: int,
        google_types: Any,
    ) -> None:
        pending_audio = np.empty(0, dtype=np.float32)
        pending_capture_at: float | None = None
        while self._is_current(generation):
            captured_chunk = await asyncio.to_thread(
                self._audio_source.get_timestamped_capture_chunk,
                0.1,
            )
            if not self._is_current(generation) or captured_chunk is None:
                continue
            samples, captured_at = captured_chunk
            with self._state_lock:
                capture_started_at = self._capture_started_at
                current_sample_rate = self._sample_rate
            if captured_at < capture_started_at or samples.size == 0:
                continue

            if pending_audio.size == 0:
                pending_capture_at = captured_at
            converted = self._resample_to_gemini_rate(
                samples,
                current_sample_rate or sample_rate,
            )
            pending_audio = np.concatenate((pending_audio, converted))
            while pending_audio.size >= AUDIO_BATCH_FRAMES:
                if not self._is_current(generation):
                    return
                audio_frames = pending_audio[:AUDIO_BATCH_FRAMES]
                pending_audio = pending_audio[AUDIO_BATCH_FRAMES:]
                pcm_audio = self._to_pcm16(audio_frames)
                send_started = monotonic()
                await session.send_realtime_input(
                    audio=google_types.Blob(
                        data=pcm_audio,
                        mime_type=f"audio/pcm;rate={GEMINI_SAMPLE_RATE}",
                    )
                )
                send_duration_ms = (monotonic() - send_started) * 1_000
                batch_captured_at = pending_capture_at or captured_at
                with self._metrics_lock:
                    self._pending_transcription_batches += 1
                    pending_batches = self._pending_transcription_batches
                    self._last_sent_capture_at = captured_at
                if self._diagnostics is not None:
                    self._diagnostics.record_transcription_batch(
                        max(0.0, time() - batch_captured_at) * 1_000,
                        send_duration_ms,
                        pending_batches,
                        batch_captured_at,
                    )
                self._record_audio_sent(AUDIO_BATCH_FRAMES)
                if pending_audio.size == 0:
                    pending_capture_at = None

    async def _receive_transcripts(
        self,
        session: _LiveSession,
        generation: int,
    ) -> None:
        async for response in session.receive():
            if not self._is_current(generation):
                return
            self._record_response_usage(response)
            content = getattr(response, "server_content", None)
            transcription = (
                getattr(content, "input_transcription", None)
                if content is not None
                else None
            )
            if transcription is None:
                continue
            text = str(getattr(transcription, "text", "") or "").strip()
            if not text:
                continue

            language = detect_transcript_language(text)
            segment = self._transcript.add(
                TranscriptSegment(
                    timestamp=datetime.now(timezone.utc),
                    language=language,
                    text=text,
                )
            )
            if segment is not None:
                self._post_event("language", language)
                self._post_event("segment", segment)
            with self._metrics_lock:
                captured_at = self._last_sent_capture_at
                response_duration_ms = (
                    max(0.0, monotonic() - self._last_audio_sent_at) * 1_000
                    if self._last_audio_sent_at
                    else 0.0
                )
                self._pending_transcription_batches = 0
            if self._diagnostics is not None:
                if captured_at:
                    self._diagnostics.record_transcription_complete(
                        captured_at,
                        time(),
                    )
                    self._diagnostics.record(
                        "gemini_transcription_response_ms",
                        response_duration_ms,
                    )
                self._diagnostics.record("pending_transcription_batches", 0)
            self._record_transcript_latency()

    @staticmethod
    def _resample_to_gemini_rate(
        samples: np.ndarray,
        source_rate: int,
    ) -> np.ndarray:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if source_rate <= 0:
            raise ValueError("The microphone sample rate must be positive.")
        if source_rate == GEMINI_SAMPLE_RATE:
            return audio
        divisor = gcd(source_rate, GEMINI_SAMPLE_RATE)
        return resample_poly(
            audio,
            GEMINI_SAMPLE_RATE // divisor,
            source_rate // divisor,
        ).astype(np.float32, copy=False)

    @staticmethod
    def _to_pcm16(samples: np.ndarray) -> bytes:
        clean_audio = np.nan_to_num(
            samples,
            copy=True,
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        pcm16 = (np.clip(clean_audio, -1.0, 1.0) * 32767).astype("<i2")
        return pcm16.tobytes()

    def _record_audio_sent(self, frame_count: int) -> None:
        with self._metrics_lock:
            self._audio_seconds_sent += frame_count / GEMINI_SAMPLE_RATE
            self._last_audio_sent_at = monotonic()
        self._publish_usage()

    def _record_transcript_latency(self) -> None:
        with self._metrics_lock:
            if self._last_audio_sent_at:
                self._latest_latency_seconds = max(
                    0.0,
                    monotonic() - self._last_audio_sent_at,
                )
        self._publish_usage()

    def _record_response_usage(self, response: object) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return
        token_count = getattr(usage, "total_token_count", None)
        if token_count is not None:
            with self._metrics_lock:
                self._latest_reported_tokens = int(token_count)
            self._publish_usage()

    def _publish_usage(self) -> None:
        with self._metrics_lock:
            audio_minutes = self._audio_seconds_sent / 60
            estimate = audio_minutes * ESTIMATED_COST_PER_AUDIO_MINUTE
            latency = self._latest_latency_seconds
            tokens = self._latest_reported_tokens
        latency_text = f"{latency:.1f}s" if latency is not None else "—"
        token_text = f"{tokens:,} reported tokens" if tokens is not None else "tokens n/a"
        self._post_event(
            "usage",
            f"Audio sent {audio_minutes:.1f} min · estimated ${estimate:.4f} · "
            f"final latency {latency_text} · {token_text}",
        )

    def _discard_queued_audio(self) -> None:
        while self._audio_source.get_timestamped_capture_chunk(timeout=0.0) is not None:
            pass

    async def _wait_for_control(self, timeout: float) -> None:
        control_event = self._control_event
        if control_event is None:
            await asyncio.sleep(timeout)
            return
        try:
            await asyncio.wait_for(control_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            control_event.clear()

    def _is_current(self, generation: int) -> bool:
        with self._state_lock:
            return (
                self._capture_active
                and self._generation == generation
                and not self._shutdown.is_set()
            )

    @staticmethod
    def _error_code(error: Exception) -> str:
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        if code is None:
            response = getattr(error, "response", None)
            code = getattr(response, "status_code", None)
        return str(code or "")

    @classmethod
    def _is_retryable(cls, error: Exception) -> bool:
        code = cls._error_code(error).upper()
        message = str(error).upper()
        if any(value in code or value in message for value in (
            "429",
            "408",
            "500",
            "502",
            "503",
            "504",
            "RESOURCE_EXHAUSTED",
            "UNAVAILABLE",
            "RATE_LIMIT",
        )):
            return True
        return _is_network_error(error)

    @classmethod
    def _describe_api_error(cls, error: Exception) -> str:
        code = cls._error_code(error).upper()
        if isinstance(error, ProxyConfigurationError):
            return str(error)
        if isinstance(error, _MissingApiKeyError):
            return "GEMINI_API_KEY is missing. Add it to the project .env file."
        if isinstance(error, _MissingGeminiDependenciesError):
            return (
                "Gemini dependencies are missing. Run "
                "'.venv\\Scripts\\python.exe -m pip install -r requirements.txt'."
            )
        if "429" in code or "RESOURCE_EXHAUSTED" in code or "RATE_LIMIT" in code:
            return "Gemini quota or rate limit reached. Check the API quota."
        if "401" in code or "UNAUTHENTICATED" in code:
            return "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
        if "403" in code or "PERMISSION_DENIED" in code:
            return (
                "Gemini denied the Live API connection. Check that the key's "
                "Google Cloud project has the Gemini API enabled and access to "
                f"{GEMINI_MODEL}; do not share the API key."
            )
        if "404" in code or "NOT_FOUND" in code:
            return (
                f"Gemini could not find {GEMINI_MODEL} on the Live API. "
                "Check the selected Google project and API version."
            )
        if "400" in code or "INVALID_ARGUMENT" in code:
            return (
                "Gemini rejected the Live transcription configuration (status 400). "
                "Check model access and API version."
            )
        if any(status in code for status in ("500", "502", "503", "504")):
            return (
                f"Gemini Live API is temporarily unavailable (HTTP {code}). "
                "Retry the question."
            )
        if _is_network_error(error):
            return "Gemini network connection failed. Check internet access and retry."
        if code:
            return f"Gemini Live WebSocket connection was rejected (HTTP {code})."
        return f"Gemini Live API error ({type(error).__name__})."

    def _fail(self, message: str) -> None:
        with self._state_lock:
            self._generation += 1
            self._capture_active = False
            self._prepare_requested = False
        self._post_event("error", message)
        self._post_event("status", "Error", message)
        if self._diagnostics is not None:
            self._diagnostics.increment("transcription_failures")
        self._wake_loop(cancel_session=True)
