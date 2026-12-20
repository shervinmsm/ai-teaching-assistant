from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from queue import Empty, Queue
from threading import Event
from time import monotonic, sleep, time
from types import SimpleNamespace
import unittest

import numpy as np
from google.genai import types
from PySide6.QtWidgets import QApplication

from audio.transcription import (
    AUDIO_BATCH_FRAMES,
    GEMINI_MODEL,
    GEMINI_SAMPLE_RATE,
    TranscriptBuffer,
    TranscriptSegment,
    TranscriptionService,
    _GeminiRuntime,
    _MissingApiKeyError,
    _MissingGeminiDependenciesError,
    detect_transcript_language,
)


class _FakeAudioSource:
    def __init__(self) -> None:
        self.chunks: Queue[tuple[np.ndarray, float]] = Queue()

    def get_timestamped_capture_chunk(
        self,
        timeout: float = 0.0,
    ) -> tuple[np.ndarray, float] | None:
        try:
            return self.chunks.get(timeout=timeout)
        except Empty:
            return None


@dataclass
class _FakeAudioBlob:
    data: bytes
    mime_type: str


class _FakeLiveSession:
    def __init__(self, transcript: str) -> None:
        self.transcript = transcript
        self.audio_chunks: list[_FakeAudioBlob] = []
        self.responses: asyncio.Queue[object] = asyncio.Queue()
        self.closed = False
        self.active_contexts = 0
        self.max_active_contexts = 0

    async def send_realtime_input(
        self,
        *,
        audio: _FakeAudioBlob | None = None,
        audio_stream_end: bool | None = None,
    ) -> None:
        del audio_stream_end
        if audio is None:
            return
        self.audio_chunks.append(audio)
        if len(self.audio_chunks) == 1:
            await self.responses.put(
                SimpleNamespace(
                    server_content=SimpleNamespace(
                        input_transcription=SimpleNamespace(text=self.transcript)
                    ),
                    usage_metadata=SimpleNamespace(total_token_count=42),
                )
            )

    async def receive(self) -> AsyncIterator[object]:
        while True:
            try:
                response = await asyncio.wait_for(self.responses.get(), timeout=0.05)
            except asyncio.TimeoutError:
                if self.closed:
                    return
                continue
            yield response


class _FakeLiveConnection:
    def __init__(self, session: _FakeLiveSession) -> None:
        self.session = session

    async def __aenter__(self) -> _FakeLiveSession:
        self.session.active_contexts += 1
        self.session.max_active_contexts = max(
            self.session.max_active_contexts,
            self.session.active_contexts,
        )
        if self.session.active_contexts > 1:
            raise AssertionError("A Live session was used concurrently.")
        return self.session

    async def __aexit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        del exception_type, exception, traceback
        self.session.active_contexts -= 1
        self.session.closed = True


class _BlockingQuestionSession:
    def __init__(self) -> None:
        self.started = Event()
        self.closed = False

    async def send_realtime_input(
        self,
        *,
        audio: _FakeAudioBlob | None = None,
        audio_stream_end: bool | None = None,
    ) -> None:
        del audio, audio_stream_end

    async def receive(self) -> AsyncIterator[object]:
        self.started.set()
        while not self.closed:
            await asyncio.sleep(0.01)
            yield SimpleNamespace(server_content=None)


class _BlockingQuestionConnection:
    def __init__(self, session: _BlockingQuestionSession) -> None:
        self.session = session

    async def __aenter__(self) -> _BlockingQuestionSession:
        return self.session

    async def __aexit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        del exception_type, exception, traceback
        self.session.closed = True


class _FakeQuotaError(Exception):
    code = 429


class _FakeLiveApi:
    def __init__(
        self,
        transcripts: tuple[str, ...],
        fail_first_connection: bool = False,
    ) -> None:
        self.transcripts = transcripts
        self.fail_first_connection = fail_first_connection
        self.failure_sent = False
        self.sessions: list[_FakeLiveSession] = []

    def connect(self, *, model: str, config: object) -> _FakeLiveConnection:
        if model != GEMINI_MODEL:
            raise AssertionError(f"Unexpected Gemini model: {model}")
        if getattr(config, "response_modalities", None) != [types.Modality.TEXT]:
            raise AssertionError("Gemini must return text only.")
        audio_config = getattr(config, "input_audio_transcription", None)
        if audio_config is None or audio_config.language_codes != []:
            raise AssertionError("Gemini must automatically detect speech language.")
        if audio_config.mode != types.AudioTranscriptionConfigMode.VERBATIM:
            raise AssertionError("Gemini transcription must use verbatim segments.")
        if self.fail_first_connection and not self.failure_sent:
            self.failure_sent = True
            raise _FakeQuotaError("RESOURCE_EXHAUSTED")
        transcript = self.transcripts[min(len(self.sessions), len(self.transcripts) - 1)]
        session = _FakeLiveSession(transcript)
        self.sessions.append(session)
        return _FakeLiveConnection(session)


class _FakeClient:
    def __init__(
        self,
        transcripts: tuple[str, ...],
        fail_first_connection: bool = False,
    ) -> None:
        self.live_api = _FakeLiveApi(transcripts, fail_first_connection)
        self.aio = SimpleNamespace(live=self.live_api, aclose=self.aclose)
        self.close_count = 0
        self.aclose_count = 0

    def close(self) -> None:
        self.close_count += 1

    async def aclose(self) -> None:
        self.aclose_count += 1


class TranscriptBufferTests(unittest.TestCase):
    def test_removes_duplicate_and_boundary_overlap(self) -> None:
        buffer = TranscriptBuffer()
        timestamp = datetime.now(timezone.utc)

        first = buffer.add(
            TranscriptSegment(timestamp, "English", "The lecture starts today.")
        )
        duplicate = buffer.add(
            TranscriptSegment(timestamp, "English", "The lecture starts today.")
        )
        overlap = buffer.add(
            TranscriptSegment(
                timestamp + timedelta(seconds=5),
                "English",
                "starts today with a review.",
            )
        )

        self.assertIsNotNone(first)
        self.assertIsNone(duplicate)
        self.assertIsNotNone(overlap)
        assert overlap is not None
        self.assertEqual(overlap.text, "with a review.")
        self.assertEqual(len(buffer.recent()), 2)

    def test_overlap_removal_keeps_words_after_punctuation_only_tokens(self) -> None:
        buffer = TranscriptBuffer()
        timestamp = datetime.now(timezone.utc)
        buffer.add(
            TranscriptSegment(
                timestamp,
                "Mixed (فارسی + English)",
                "We discuss the NLP.",
            )
        )

        overlap = buffer.add(
            TranscriptSegment(
                timestamp + timedelta(seconds=2),
                "Mixed (فارسی + English)",
                "... the NLP، حالا ادامه می‌دهیم",
            )
        )

        self.assertIsNotNone(overlap)
        assert overlap is not None
        self.assertEqual(overlap.text, "حالا ادامه می‌دهیم")

    def test_discards_history_older_than_retention(self) -> None:
        buffer = TranscriptBuffer(max_age=timedelta(seconds=10))
        now = datetime.now(timezone.utc)
        buffer.add(TranscriptSegment(now - timedelta(seconds=20), "English", "Old."))
        buffer.add(TranscriptSegment(now, "Persian (فارسی)", "New."))

        self.assertEqual([segment.text for segment in buffer.recent(now)], ["New."])

    def test_caps_history_segment_count(self) -> None:
        buffer = TranscriptBuffer(max_segments=2)
        now = datetime.now(timezone.utc)
        for index in range(3):
            buffer.add(
                TranscriptSegment(
                    now + timedelta(seconds=index),
                    "English",
                    f"Segment {index}.",
                )
            )

        self.assertEqual(
            [segment.text for segment in buffer.recent(now + timedelta(seconds=2))],
            ["Segment 1.", "Segment 2."],
        )

    def test_detects_english_persian_and_mixed_text(self) -> None:
        self.assertEqual(detect_transcript_language("Hello, class."), "English")
        self.assertEqual(detect_transcript_language("سلام کلاس."), "Persian (فارسی)")
        self.assertEqual(
            detect_transcript_language("سلام class."),
            "Mixed (فارسی + English)",
        )


class TranscriptionServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def _create_client_factory(
        self,
        transcripts: tuple[str, ...],
        fail_first_connection: bool = False,
        factory_calls: list[None] | None = None,
    ) -> tuple[Callable[[], _GeminiRuntime], _FakeClient]:
        client = _FakeClient(transcripts, fail_first_connection)
        runtime = _GeminiRuntime(
            client=client,
            types=types,
        )

        def create_runtime() -> _GeminiRuntime:
            if factory_calls is not None:
                factory_calls.append(None)
            return runtime

        return create_runtime, client

    def test_question_runtime_reuse_opens_distinct_live_sessions(self) -> None:
        source = _FakeAudioSource()
        factory_calls: list[None] = []
        client_factory, client = self._create_client_factory(
            ("What is the main idea?", "What is the second idea?"),
            factory_calls=factory_calls,
        )
        service = TranscriptionService(source, client_factory=client_factory)
        try:
            first_question = service._transcribe_question_sync(
                np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1,
                GEMINI_SAMPLE_RATE,
            )
            second_question = service._transcribe_question_sync(
                np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1,
                GEMINI_SAMPLE_RATE,
            )

            self.assertEqual(first_question, "What is the main idea?")
            self.assertEqual(second_question, "What is the second idea?")
            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(len(client.live_api.sessions), 2)
            self.assertIsNot(
                client.live_api.sessions[0],
                client.live_api.sessions[1],
            )
            self.assertTrue(client.live_api.sessions[0].audio_chunks)
            self.assertTrue(client.live_api.sessions[1].audio_chunks)
            self.assertEqual(
                client.live_api.sessions[0].max_active_contexts,
                1,
            )
            self.assertEqual(
                client.live_api.sessions[1].max_active_contexts,
                1,
            )
        finally:
            service.shutdown()

    def test_cancelling_active_question_closes_session_and_unblocks_next_turn(self) -> None:
        client_factory, client = self._create_client_factory(
            ("Replacement question.",)
        )
        original_connect = client.live_api.connect
        blocked_session = _BlockingQuestionSession()
        connection_count = 0

        def connect(*, model: str, config: object) -> object:
            nonlocal connection_count
            connection_count += 1
            if connection_count == 1:
                return _BlockingQuestionConnection(blocked_session)
            return original_connect(model=model, config=config)

        client.live_api.connect = connect
        service = TranscriptionService(
            _FakeAudioSource(),
            client_factory=client_factory,
        )
        transcribed: list[tuple[str, int]] = []
        service.question_transcribed.connect(
            lambda question, turn_id: transcribed.append((question, turn_id))
        )
        audio = np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1
        try:
            self.assertTrue(service.transcribe_question(audio, GEMINI_SAMPLE_RATE, 1))
            self.assertTrue(blocked_session.started.wait(timeout=2.0))

            service.cancel_question_transcription()
            self.assertTrue(service.transcribe_question(audio, GEMINI_SAMPLE_RATE, 2))
            self.assertTrue(
                self._wait_until(
                    lambda: transcribed == [("Replacement question.", 2)]
                )
            )
            self.assertTrue(blocked_session.closed)
            self.assertEqual(len(client.live_api.sessions), 1)
            self.assertIsNotNone(service._question_runtime)
            self.assertIs(service._question_runtime.client, client)
        finally:
            service.shutdown()

    def test_question_runtime_is_closed_on_service_shutdown(self) -> None:
        source = _FakeAudioSource()
        client_factory, client = self._create_client_factory(
            ("A reusable question.",)
        )
        service = TranscriptionService(source, client_factory=client_factory)
        service._transcribe_question_sync(
            np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1,
            GEMINI_SAMPLE_RATE,
        )

        service.shutdown()

        self.assertTrue(
            self._wait_until(
                lambda: client.close_count == 1 and client.aclose_count == 1
            )
        )
        self.assertIsNone(service._question_runtime)

    def test_question_runtime_initialization_failure_recovers(self) -> None:
        source = _FakeAudioSource()
        factory_calls = 0
        client = _FakeClient(("Recovered question.",))
        runtime = _GeminiRuntime(client=client, types=types)

        def create_runtime() -> _GeminiRuntime:
            nonlocal factory_calls
            factory_calls += 1
            if factory_calls == 1:
                raise RuntimeError("temporary initialization failure")
            return runtime

        service = TranscriptionService(source, client_factory=create_runtime)
        try:
            with self.assertRaisesRegex(
                RuntimeError,
                "temporary initialization failure",
            ):
                service._transcribe_question_sync(
                    np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1,
                    GEMINI_SAMPLE_RATE,
                )

            question = service._transcribe_question_sync(
                np.ones(GEMINI_SAMPLE_RATE, dtype=np.float32) * 0.1,
                GEMINI_SAMPLE_RATE,
            )

            self.assertEqual(question, "Recovered question.")
            self.assertEqual(factory_calls, 2)
            self.assertEqual(len(client.live_api.sessions), 1)
        finally:
            service.shutdown()

    def test_streams_english_and_persian_then_restarts(self) -> None:
        source = _FakeAudioSource()
        client_factory, client = self._create_client_factory(
            ("Hello from class.", "سلام کلاس.")
        )
        service = TranscriptionService(source, client_factory=client_factory)
        segments: list[TranscriptSegment] = []
        usage_updates: list[str] = []
        model_ready_count: list[None] = []
        stopped = Event()
        service.segment_ready.connect(
            lambda segment: segments.append(segment)
            if isinstance(segment, TranscriptSegment)
            else None
        )
        service.usage_changed.connect(usage_updates.append)
        service.model_ready.connect(lambda: model_ready_count.append(None))

        def capture_stopped_status(status: str, detail: str) -> None:
            del detail
            if status == "Stopped":
                stopped.set()

        service.status_changed.connect(capture_stopped_status)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(lambda: len(model_ready_count) == 1))

            service.start_capture(GEMINI_SAMPLE_RATE)
            self._push_audio(source)
            self.assertTrue(self._wait_until(lambda: len(segments) == 1))
            self.assertEqual(segments[0].language, "English")
            self.assertEqual(segments[0].text, "Hello from class.")
            self.assertTrue(
                self._wait_until(
                    lambda: bool(client.live_api.sessions)
                    and bool(client.live_api.sessions[0].audio_chunks)
                )
            )
            audio_blob = client.live_api.sessions[0].audio_chunks[0]
            self.assertEqual(audio_blob.mime_type, "audio/pcm;rate=16000")
            self.assertEqual(len(audio_blob.data), AUDIO_BATCH_FRAMES * 2)
            self.assertTrue(self._wait_until(lambda: bool(usage_updates)))
            self.assertIn("estimated $", usage_updates[-1])

            service.pause_capture()
            self.assertTrue(
                self._wait_until(lambda: client.live_api.sessions[0].closed)
            )
            sent_before_pause = len(client.live_api.sessions[0].audio_chunks)
            self._push_audio(source)
            sleep(0.15)
            self.assertEqual(
                len(client.live_api.sessions[0].audio_chunks),
                sent_before_pause,
            )

            service.stop_capture()
            service.prepare()
            self.assertTrue(self._wait_until(lambda: len(model_ready_count) == 2))
            service.start_capture(GEMINI_SAMPLE_RATE)
            self._push_audio(source)
            self.assertTrue(self._wait_until(lambda: len(segments) == 2))
            self.assertEqual(segments[1].language, "Persian (فارسی)")
            self.assertEqual(segments[1].text, "سلام کلاس.")
            self.assertTrue(
                self._wait_until(
                    lambda: len(client.live_api.sessions) >= 2
                    and client.live_api.sessions[1].closed is False
                )
            )
            self.assertTrue(
                self._wait_until(
                    lambda: any("reported tokens" in update for update in usage_updates)
                )
            )

            service.stop_capture()
            self.assertTrue(self._wait_until(stopped.is_set))
            self.assertEqual(len(service.get_recent_transcript()), 2)
        finally:
            service.shutdown()

    def test_resamples_fallback_device_rate_to_gemini_format(self) -> None:
        resampled = TranscriptionService._resample_to_gemini_rate(
            np.zeros(48_000, dtype=np.float32),
            48_000,
        )
        self.assertEqual(resampled.size, GEMINI_SAMPLE_RATE)
        self.assertEqual(
            len(TranscriptionService._to_pcm16(resampled)),
            GEMINI_SAMPLE_RATE * 2,
        )

    def test_live_handshake_errors_report_http_status_and_retry_server_failures(self) -> None:
        class HandshakeRejected(Exception):
            def __init__(self, status_code: int) -> None:
                self.response = SimpleNamespace(status_code=status_code)

        forbidden = HandshakeRejected(403)
        server_error = HandshakeRejected(503)

        self.assertEqual(TranscriptionService._error_code(forbidden), "403")
        self.assertIn(
            "denied the Live API connection",
            TranscriptionService._describe_api_error(forbidden),
        )
        self.assertIn(
            "HTTP 503",
            TranscriptionService._describe_api_error(server_error),
        )
        self.assertTrue(TranscriptionService._is_retryable(server_error))
        self.assertFalse(TranscriptionService._is_retryable(forbidden))

    def test_quota_errors_retry_without_sending_queued_audio(self) -> None:
        source = _FakeAudioSource()
        client_factory, client = self._create_client_factory(
            ("Recovered after retry.",),
            fail_first_connection=True,
        )
        service = TranscriptionService(source, client_factory=client_factory)
        segments: list[TranscriptSegment] = []
        statuses: list[str] = []
        service.segment_ready.connect(
            lambda segment: segments.append(segment)
            if isinstance(segment, TranscriptSegment)
            else None
        )
        service.status_changed.connect(
            lambda status, detail: statuses.append(detail)
            if status == "Processing"
            else None
        )
        model_ready = Event()
        service.model_ready.connect(model_ready.set)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(model_ready.is_set))
            service.start_capture(GEMINI_SAMPLE_RATE)
            self.assertTrue(
                self._wait_until(
                    lambda: any("quota or rate limit" in status for status in statuses)
                )
            )
            self.assertTrue(
                self._wait_until(lambda: len(client.live_api.sessions) == 1)
            )
            self._push_audio(source)
            self.assertTrue(self._wait_until(lambda: len(segments) == 1, timeout=4.0))
            self.assertEqual(segments[0].text, "Recovered after retry.")
        finally:
            service.stop_capture()
            service.shutdown()

    def test_missing_api_key_is_reported_without_revealing_a_secret(self) -> None:
        source = _FakeAudioSource()

        def fail_client_creation() -> _GeminiRuntime:
            raise _MissingApiKeyError(
                "GEMINI_API_KEY is missing. Add it to the project .env file."
            )

        service = TranscriptionService(source, client_factory=fail_client_creation)
        errors: list[str] = []
        service.error_occurred.connect(errors.append)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(lambda: bool(errors)))
            self.assertIn("GEMINI_API_KEY", errors[0])
            self.assertNotIn("secret", errors[0].lower())
        finally:
            service.shutdown()

    def test_missing_gemini_sdk_dependencies_are_reported(self) -> None:
        source = _FakeAudioSource()

        def fail_client_creation() -> _GeminiRuntime:
            raise _MissingGeminiDependenciesError("not shown")

        service = TranscriptionService(source, client_factory=fail_client_creation)
        errors: list[str] = []
        service.error_occurred.connect(errors.append)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(lambda: bool(errors)))
            self.assertIn("pip install -r requirements.txt", errors[0])
        finally:
            service.shutdown()

    @staticmethod
    def _push_audio(source: _FakeAudioSource) -> None:
        source.chunks.put((np.full(AUDIO_BATCH_FRAMES, 0.1, dtype=np.float32), time()))

    def _wait_until(
        self,
        predicate: Callable[[], bool],
        timeout: float = 5.0,
    ) -> bool:
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            self.application.processEvents()
            if predicate():
                return True
            sleep(0.01)
        self.application.processEvents()
        return predicate()


if __name__ == "__main__":
    unittest.main()
