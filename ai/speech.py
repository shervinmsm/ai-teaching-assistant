"""Gemini speech generation for voice interaction."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Awaitable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Callable, cast

import numpy as np
from PySide6.QtCore import QObject, Signal

from config import GEMINI_TTS_MODEL
from diagnostics.performance import PerformanceDiagnostics
from networking.gemini_proxy import ProxyConfigurationError, create_gemini_client

TTS_REQUEST_TIMEOUT_MS = 90_000
TTS_MAX_TEXT_CHARACTERS = 6_000
TTS_SAMPLE_RATE = 24_000
TTS_STREAM_CHUNK_FRAMES = 24_000
TTS_STYLE_TEMPLATE = "Speak naturally at {speed:.2f}x speed."
MAX_PENDING_SENTENCE_JOBS = 8


class SpeechGenerationError(RuntimeError):
    """Gemini could not generate a playable speech response."""


@dataclass(frozen=True)
class _SpeechRuntime:
    client: Any


def _create_speech_runtime() -> _SpeechRuntime:
    try:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise SpeechGenerationError(
            "Gemini speech dependencies are missing. Install requirements.txt."
        ) from error

    env_file = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_file, override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise SpeechGenerationError(
            "GEMINI_API_KEY is missing. Add it to the project .env file and restart."
        )
    try:
        client = create_gemini_client(
            genai,
            api_key.strip(),
            types,
            api_version="v1beta",
            timeout_ms=TTS_REQUEST_TIMEOUT_MS,
        )
    except ProxyConfigurationError as error:
        raise SpeechGenerationError(str(error)) from error
    except Exception as error:
        raise SpeechGenerationError(_explain_speech_error(error)) from error
    return _SpeechRuntime(client=client)


def _explain_speech_error(error: Exception) -> str:
    searchable = f"{type(error).__name__} {error}".casefold()
    if any(token in searchable for token in ("429", "quota", "rate limit", "resource_exhausted")):
        return "Gemini speech quota or rate limit reached. Wait briefly, then try again."
    if any(token in searchable for token in ("401", "403", "api key", "unauthenticated")):
        return "Gemini speech authentication failed. Check GEMINI_API_KEY in .env."
    if any(token in searchable for token in ("timeout", "connection", "network", "503", "502")):
        return "Could not reach Gemini speech generation. Check your internet connection."
    return f"Gemini speech generation failed ({type(error).__name__}): {error}"


class GeminiSpeechService(QObject):
    """Generate speech off the GUI thread and ignore stale results after interruption."""

    status_changed = Signal(str)
    audio_chunk_ready = Signal(object, int, int, int)
    speech_completed = Signal(int, int)
    speech_turn_completed = Signal(int, int)
    usage_changed = Signal(str)
    error_occurred = Signal(str, int, int)

    def __init__(
        self,
        runtime_factory: Callable[[], _SpeechRuntime] = _create_speech_runtime,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        super().__init__()
        self._runtime_factory = runtime_factory
        self._diagnostics = diagnostics
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ClassroomAI-Speech",
        )
        self._lock = Lock()
        self._generation = 0
        self._future: Future[None] | None = None
        self._active_stream: object | None = None
        self._pending_sentence_futures: set[Future[None]] = set()
        self._turn_id: int | None = None
        self._turn_generation: int | None = None
        self._turn_finished = False
        self._turn_completed = False
        self._turn_started_at: float | None = None
        self._tts_first_request_recorded = False
        self._tts_first_audio_recorded = False
        self._closed = False

    def speak(
        self,
        text: str,
        voice: str,
        speed: float,
        turn_id: int = -1,
    ) -> bool:
        spoken_text = text.strip()
        if not spoken_text:
            self.error_occurred.emit("There is no answer to speak.", turn_id, -1)
            return False
        if len(spoken_text) > TTS_MAX_TEXT_CHARACTERS:
            self.error_occurred.emit(
                f"Spoken responses are limited to {TTS_MAX_TEXT_CHARACTERS:,} characters.",
                turn_id,
                -1,
            )
            return False
        if not 0.75 <= speed <= 1.5:
            self.error_occurred.emit(
                "Speaking speed must be between 0.75x and 1.5x.",
                turn_id,
                -1,
            )
            return False
        with self._lock:
            if self._closed:
                self.error_occurred.emit(
                    "Gemini speech is shutting down.",
                    turn_id,
                    -1,
                )
                return False
            self._generation += 1
            generation = self._generation
        self.status_changed.emit("Generating speech...")
        try:
            future = self._executor.submit(
                self._generate,
                spoken_text,
                voice,
                speed,
                generation,
                turn_id,
            )
        except RuntimeError as error:
            self.error_occurred.emit(
                f"Could not start speech generation: {error}",
                turn_id,
                generation,
            )
            return False
        with self._lock:
            accepted = generation == self._generation and not self._closed
            if accepted:
                self._future = future
        if not accepted:
            future.cancel()
        if self._diagnostics is not None:
            self._diagnostics.task_delta("speech_generation", 1)
        future.add_done_callback(
            lambda completed: self._complete(completed, generation, turn_id)
        )
        return True

    def cancel(self) -> None:
        with self._lock:
            self._generation += 1
            future = self._future
            stream = self._active_stream
            sentence_futures = tuple(self._pending_sentence_futures)
            self._active_stream = None
            self._future = None
            self._pending_sentence_futures = set()
            self._turn_finished = False
            self._turn_completed = False
            self._turn_id = None
            self._turn_generation = None
            self._turn_started_at = None
            self._tts_first_request_recorded = False
            self._tts_first_audio_recorded = False
            self._turn_started_at = None
            self._tts_first_request_recorded = False
            self._tts_first_audio_recorded = False
        if future is not None:
            future.cancel()
        for sentence_future in sentence_futures:
            sentence_future.cancel()
        self._close_stream(stream)
        self.status_changed.emit("Speech generation cancelled.")

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def begin_turn(self, turn_id: int) -> int | None:
        """Start one ordered TTS generation for a voice turn."""
        with self._lock:
            if self._closed:
                return None
            old_futures = tuple(self._pending_sentence_futures)
            old_stream = self._active_stream
            old_legacy_future = self._future
            self._pending_sentence_futures = set()
            self._active_stream = None
            self._future = None
            self._turn_finished = False
            self._turn_completed = False
            self._generation += 1
            generation = self._generation
            self._turn_id = turn_id
            self._turn_generation = generation
            self._turn_finished = False
            self._turn_completed = False
            self._turn_started_at = monotonic()
            self._tts_first_request_recorded = False
            self._tts_first_audio_recorded = False
        if old_legacy_future is not None:
            old_legacy_future.cancel()
        for old_future in old_futures:
            old_future.cancel()
        self._close_stream(old_stream)
        self.status_changed.emit("Generating incremental speech...")
        return generation

    def enqueue_sentence(
        self,
        text: str,
        voice: str,
        speed: float,
        turn_id: int,
        generation: int,
    ) -> bool:
        """Enqueue one complete sentence behind all earlier sentences."""
        spoken_text = text.strip()
        if not spoken_text:
            return True
        if len(spoken_text) > TTS_MAX_TEXT_CHARACTERS:
            self.error_occurred.emit(
                f"Spoken responses are limited to "
                f"{TTS_MAX_TEXT_CHARACTERS:,} characters.",
                turn_id,
                generation,
            )
            return False
        with self._lock:
            if (
                self._closed
                or self._turn_id != turn_id
                or self._turn_generation != generation
                or self._turn_completed
            ):
                return False
            if len(self._pending_sentence_futures) >= MAX_PENDING_SENTENCE_JOBS:
                saturation = True
            else:
                saturation = False
        if saturation:
            self.error_occurred.emit(
                "Speech sentence queue is full; this sentence was not generated.",
                turn_id,
                generation,
            )
            return False
        try:
            future = self._executor.submit(
                self._generate,
                spoken_text,
                voice,
                speed,
                generation,
                turn_id,
                False,
            )
        except RuntimeError as error:
            self.error_occurred.emit(
                f"Could not start incremental speech: {error}",
                turn_id,
                generation,
            )
            return False
        with self._lock:
            if (
                self._closed
                or self._turn_id != turn_id
                or self._turn_generation != generation
                or self._turn_completed
            ):
                future.cancel()
                return False
            self._pending_sentence_futures.add(future)
        if self._diagnostics is not None:
            self._diagnostics.task_delta("speech_generation", 1)
        future.add_done_callback(
            lambda completed: self._complete_sentence_future(
                completed,
                turn_id,
                generation,
            )
        )
        return True

    def finish_turn(self, turn_id: int, generation: int) -> bool:
        with self._lock:
            if (
                self._closed
                or self._turn_id != turn_id
                or self._turn_generation != generation
                or self._turn_completed
            ):
                return False
            self._turn_finished = True
        self._maybe_complete_turn(turn_id, generation)
        return True

    def _complete_sentence_future(
        self,
        future: Future[None],
        turn_id: int,
        generation: int,
    ) -> None:
        if self._diagnostics is not None:
            self._diagnostics.task_delta("speech_generation", -1)
        error_message = ""
        try:
            future.result()
        except Exception as error:
            error_message = str(error)
        with self._lock:
            self._pending_sentence_futures.discard(future)
            stale = (
                self._closed
                or self._turn_id != turn_id
                or self._turn_generation != generation
            )
        if error_message and not stale:
            self.error_occurred.emit(error_message, turn_id, generation)
        if not stale:
            self._maybe_complete_turn(turn_id, generation)

    def _maybe_complete_turn(self, turn_id: int, generation: int) -> None:
        with self._lock:
            if (
                self._closed
                or self._turn_id != turn_id
                or self._turn_generation != generation
                or not self._turn_finished
                or self._turn_completed
                or self._pending_sentence_futures
            ):
                return
            self._turn_completed = True
        self.speech_turn_completed.emit(turn_id, generation)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            future = self._future
            stream = self._active_stream
            sentence_futures = tuple(self._pending_sentence_futures)
            self._active_stream = None
            self._future = None
            self._pending_sentence_futures = set()
            self._turn_finished = False
            self._turn_completed = False
            self._turn_id = None
            self._turn_generation = None
        if future is not None:
            future.cancel()
        for sentence_future in sentence_futures:
            sentence_future.cancel()
        self._close_stream(stream)
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _close_stream(self, stream: object | None) -> None:
        if stream is None:
            return
        close = getattr(stream, "close", None)
        if not callable(close):
            return
        try:
            close()
        except Exception as error:
            if self._diagnostics is not None:
                self._diagnostics.increment("speech_stream_close_failures")
            self.status_changed.emit(
                f"Could not close the cancelled Gemini speech stream: "
                f"{type(error).__name__}: {error}"
            )

    def _generate(
        self,
        text: str,
        voice: str,
        speed: float,
        generation: int = 0,
        turn_id: int = -1,
        emit_completed: bool = True,
    ) -> None:
        runtime = self._runtime_factory()
        request_started = monotonic()
        stream: Iterable[object] | None = None
        try:
            with self._lock:
                if (
                    not self._tts_first_request_recorded
                    and self._turn_started_at is not None
                    and self._turn_generation == generation
                ):
                    self._tts_first_request_recorded = True
                    first_request_ms = (
                        monotonic() - self._turn_started_at
                    ) * 1_000
                else:
                    first_request_ms = None
            if first_request_ms is not None and self._diagnostics is not None:
                self._diagnostics.record_tts_first_request(first_request_ms)
            stream = runtime.client.interactions.create(
                model=GEMINI_TTS_MODEL,
                input=[
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": text,
                                "annotations": [
                                    {
                                        "type": "speech_metadata",
                                        "style": TTS_STYLE_TEMPLATE.format(speed=speed),
                                    }
                                ],
                            }
                        ],
                    }
                ],
                response_format={
                    "type": "audio",
                    "mime_type": "audio/l16",
                    "sample_rate": TTS_SAMPLE_RATE,
                },
                generation_config={
                    "speech_config": [{"voice": voice}],
                },
                stream=True,
            )
            with self._lock:
                is_current = not self._closed and generation == self._generation
                if is_current:
                    self._active_stream = stream
            if not is_current:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
                return
            pending_audio = bytearray()
            emitted_audio = False
            emitted_frames = 0
            target_chunk_bytes = TTS_STREAM_CHUNK_FRAMES * 2
            for event in stream:
                if not self._is_current(generation):
                    return
                if getattr(event, "event_type", None) != "step.delta":
                    continue
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) != "audio":
                    continue
                encoded_audio = getattr(delta, "data", None)
                if not isinstance(encoded_audio, (str, bytes)):
                    continue
                try:
                    pending_audio.extend(
                        base64.b64decode(encoded_audio, validate=True)
                    )
                except ValueError as error:
                    raise SpeechGenerationError(
                        "Gemini streamed speech in an invalid base64 format."
                    ) from error
                while len(pending_audio) >= target_chunk_bytes:
                    raw_audio = bytes(pending_audio[:target_chunk_bytes])
                    del pending_audio[:target_chunk_bytes]
                    self._emit_audio(raw_audio, generation, turn_id)
                    emitted_frames += len(raw_audio) // 2
                    emitted_audio = True
            if not self._is_current(generation):
                return
            if len(pending_audio) >= 2:
                usable_bytes = len(pending_audio) - (len(pending_audio) % 2)
                raw_audio = bytes(pending_audio[:usable_bytes])
                self._emit_audio(raw_audio, generation, turn_id)
                emitted_frames += len(raw_audio) // 2
                emitted_audio = True
            if not emitted_audio:
                raise SpeechGenerationError(
                    "Gemini speech generation returned no audio output."
                )
            self.usage_changed.emit(
                self._estimate_cost(text, emitted_frames / TTS_SAMPLE_RATE)
            )
            if emit_completed:
                self.speech_completed.emit(turn_id, generation)
        except SpeechGenerationError:
            raise
        except Exception as error:
            raise SpeechGenerationError(_explain_speech_error(error)) from error
        finally:
            try:
                if stream is not None:
                    close = getattr(stream, "close", None)
                    try:
                        if callable(close):
                            close()
                    finally:
                        with self._lock:
                            if self._active_stream is stream:
                                self._active_stream = None
                close = getattr(runtime.client, "close", None)
                if callable(close):
                    close()
                async_client = getattr(runtime.client, "aio", None)
                aclose = getattr(async_client, "aclose", None)
                if callable(aclose):

                    async def close_async_client() -> None:
                        await cast(Awaitable[None], aclose())

                    asyncio.run(close_async_client())
            finally:
                if self._diagnostics is not None:
                    self._diagnostics.record_gemini_request(
                        (monotonic() - request_started) * 1_000,
                        operation="speech",
                    )

    def _emit_audio(
        self,
        raw_audio: bytes,
        generation: int,
        turn_id: int,
    ) -> None:
        if not self._is_current(generation):
            return
        samples = np.frombuffer(raw_audio, dtype="<i2").astype(np.float32) / 32768
        with self._lock:
            if (
                not self._tts_first_audio_recorded
                and self._turn_started_at is not None
                and self._turn_generation == generation
            ):
                self._tts_first_audio_recorded = True
                first_audio_ms = (
                    monotonic() - self._turn_started_at
                ) * 1_000
            else:
                first_audio_ms = None
        if first_audio_ms is not None and self._diagnostics is not None:
            self._diagnostics.record_tts_first_audio(first_audio_ms)
        self.audio_chunk_ready.emit(
            samples,
            TTS_SAMPLE_RATE,
            turn_id,
            generation,
        )

    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return not self._closed and generation == self._generation

    @staticmethod
    def _estimate_cost(text: str, duration_seconds: float) -> str:
        if date.today() < date(2027, 1, 1):
            input_price_per_million = 0.50
            output_price_per_million = 9.00
        else:
            input_price_per_million = 1.00
            output_price_per_million = 18.00
        estimated_input_tokens = (len(text) + 3) // 4
        estimated_audio_tokens = duration_seconds * 25
        estimated_cost = (
            estimated_input_tokens * input_price_per_million
            + estimated_audio_tokens * output_price_per_million
        ) / 1_000_000
        return (
            f"TTS audio {duration_seconds:.1f}s · estimated "
            f"${estimated_cost:.6f} paid-tier usage"
        )

    def _complete(
        self,
        future: Future[None],
        generation: int,
        turn_id: int,
    ) -> None:
        if self._diagnostics is not None:
            self._diagnostics.task_delta("speech_generation", -1)
        try:
            future.result()
            error_message = ""
        except Exception as error:
            error_message = str(error)

        with self._lock:
            if self._closed or generation != self._generation:
                return
            self._future = None
        if error_message:
            self.error_occurred.emit(error_message, turn_id, generation)
