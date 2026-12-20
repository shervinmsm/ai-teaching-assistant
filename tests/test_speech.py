from __future__ import annotations

import base64
from collections.abc import Callable
from io import BytesIO
import os
from threading import Event
from time import monotonic, sleep
import wave
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from ai.speech import (
    GEMINI_TTS_MODEL,
    GeminiSpeechService,
    _SpeechRuntime,
)


def _wav_bytes() -> bytes:
    output = BytesIO()
    samples = (np.array([0, 1_000, -1_000, 0], dtype="<i2")).tobytes()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24_000)
        wav_file.writeframes(samples)
    return output.getvalue()


class _FakeInteractions:
    def __init__(self) -> None:
        self.request: dict[str, object] | None = None

    def create(self, **request: object) -> object:
        self.request = request
        with wave.open(BytesIO(_wav_bytes()), "rb") as wav_file:
            pcm = wav_file.readframes(wav_file.getnframes())
        return [
            SimpleNamespace(
                event_type="step.delta",
                delta=SimpleNamespace(
                    type="audio",
                    data=base64.b64encode(pcm).decode("ascii"),
                ),
            )
        ]


class _FakeClient:
    def __init__(self, interactions: object | None = None) -> None:
        self.interactions = interactions or _FakeInteractions()
        self.closed = False

    def close(self) -> None:
        self.closed = True


class GeminiSpeechTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_speech_request_uses_documented_tts_model_and_voice(self) -> None:
        client = _FakeClient()
        service = GeminiSpeechService(
            runtime_factory=lambda: _SpeechRuntime(client=client)
        )
        try:
            audio_chunks: list[tuple[np.ndarray, int, int, int]] = []
            completed: list[tuple[int, int]] = []
            service.audio_chunk_ready.connect(
                lambda samples, sample_rate, turn_id, generation: audio_chunks.append(
                    (samples, sample_rate, turn_id, generation)
                )
            )
            service.speech_completed.connect(
                lambda turn_id, generation: completed.append((turn_id, generation))
            )
            service._generate(
                "The answer is 42.",
                "Kore",
                1.1,
                generation=0,
                turn_id=7,
            )

            self.assertEqual(len(audio_chunks), 1)
            samples, sample_rate, turn_id, generation = audio_chunks[0]
            self.assertEqual(sample_rate, 24_000)
            self.assertEqual(samples.shape, (4,))
            self.assertEqual((turn_id, generation), (7, 0))
            self.assertEqual(completed, [(7, 0)])
            assert client.interactions.request is not None
            request = client.interactions.request
            self.assertEqual(request["model"], GEMINI_TTS_MODEL)
            self.assertEqual(
                request["response_format"],
                {
                    "type": "audio",
                    "mime_type": "audio/l16",
                    "sample_rate": 24_000,
                },
            )
            self.assertTrue(request["stream"])
            self.assertEqual(
                request["generation_config"],
                {"speech_config": [{"voice": "Kore"}]},
            )
            input_data = request["input"]
            assert isinstance(input_data, list)
            content = input_data[0]["content"]
            self.assertEqual(content[0]["text"], "The answer is 42.")
            self.assertIn("1.10x", content[0]["annotations"][0]["style"])
            self.assertTrue(client.closed)
        finally:
            service.shutdown()

    def test_incremental_turn_reports_tts_error_without_stopping_remaining_work(self) -> None:
        class FailingInteractions:
            def create(self, **request: object) -> object:
                del request
                raise RuntimeError("blocking")

        client = _FakeClient(FailingInteractions())
        service = GeminiSpeechService(
            runtime_factory=lambda: _SpeechRuntime(client=client)
        )
        errors: list[tuple[str, int, int]] = []
        completed: list[tuple[int, int]] = []
        service.error_occurred.connect(
            lambda message, turn_id, generation: errors.append(
                (message, turn_id, generation)
            )
        )
        service.speech_turn_completed.connect(
            lambda turn_id, generation: completed.append((turn_id, generation))
        )
        try:
            generation = service.begin_turn(28)
            assert generation is not None
            self.assertTrue(
                service.enqueue_sentence(
                    "A sentence.",
                    "Kore",
                    1.0,
                    28,
                    generation,
                )
            )
            self.assertTrue(service.finish_turn(28, generation))
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: bool(errors),
                    timeout=3.0,
                )
            )
            self.assertIn("blocking", errors[0][0])
        finally:
            service.shutdown()

    def test_incremental_turn_queue_is_bounded_and_cancellable(self) -> None:
        release = Event()

        def blocking_generate(
            text: str,
            voice: str,
            speed: float,
            generation: int,
            turn_id: int,
            emit_completed: bool = True,
        ) -> None:
            del text, voice, speed, generation, turn_id, emit_completed
            release.wait(timeout=5.0)

        client = _FakeClient()
        service = GeminiSpeechService(
            runtime_factory=lambda: _SpeechRuntime(client=client)
        )
        completed: list[tuple[int, int]] = []
        service.speech_turn_completed.connect(
            lambda turn_id, generation: completed.append((turn_id, generation))
        )
        try:
            generation = service.begin_turn(31)
            assert generation is not None
            with patch.object(
                service,
                "_generate",
                side_effect=blocking_generate,
            ):
                for index in range(8):
                    self.assertTrue(
                        service.enqueue_sentence(
                            f"Sentence {index}.",
                            "Kore",
                            1.0,
                            31,
                            generation,
                        )
                    )
                self.assertFalse(
                    service.enqueue_sentence(
                        "Oversized queue sentence.",
                        "Kore",
                        1.0,
                        31,
                        generation,
                    )
                )
                service.cancel()
                release.set()
                sleep(0.05)
                self.assertEqual(completed, [])
                self.assertEqual(service._pending_sentence_futures, set())
        finally:
            release.set()
            service.shutdown()

    def test_incremental_turn_waits_for_all_sentences_then_completes_once(self) -> None:
        interactions = _InterruptibleInteractions()
        client = _FakeClient(interactions)
        service = GeminiSpeechService(
            runtime_factory=lambda: _SpeechRuntime(client=client)
        )
        completed: list[tuple[int, int]] = []
        service.speech_turn_completed.connect(
            lambda turn_id, generation: completed.append((turn_id, generation))
        )
        try:
            generation = service.begin_turn(21)
            assert generation is not None
            self.assertTrue(
                service.enqueue_sentence(
                    "First sentence.",
                    "Kore",
                    1.0,
                    21,
                    generation,
                )
            )
            self.assertTrue(
                interactions.stream_created[0].wait(timeout=2.0)
            )
            self.assertTrue(
                service.enqueue_sentence(
                    "Second sentence.",
                    "Kore",
                    1.0,
                    21,
                    generation,
                )
            )
            self.assertTrue(service.finish_turn(21, generation))
            sleep(0.05)
            self.assertEqual(completed, [])

            interactions.blocking_streams[0].close()
            self.assertTrue(
                interactions.stream_created[1].wait(timeout=2.0)
            )
            sleep(0.05)
            self.assertEqual(completed, [])

            interactions.blocking_streams[1].close()
            self.assertTrue(
                _wait_for(self.application, lambda: bool(completed), timeout=3.0)
            )
            self.assertEqual(completed, [(21, generation)])
            self.assertFalse(service.finish_turn(21, generation))
            self.assertEqual(completed, [(21, generation)])
        finally:
            service.shutdown()

    def test_interruptions_close_active_stream_and_bound_worker_resources(self) -> None:
        interactions = _InterruptibleInteractions()
        clients: list[_FakeClient] = []

        def create_runtime() -> _SpeechRuntime:
            client = _FakeClient(interactions)
            clients.append(client)
            return _SpeechRuntime(client=client)

        service = GeminiSpeechService(runtime_factory=create_runtime)
        audio_turns: list[int] = []
        completed: list[int] = []
        errors: list[tuple[str, int, int]] = []
        completed_event = Event()
        service.audio_chunk_ready.connect(
            lambda samples, sample_rate, turn_id, generation: audio_turns.append(
                turn_id
            )
        )

        def on_completed(turn_id: int, generation: int) -> None:
            completed.append(turn_id)
            completed_event.set()

        service.speech_completed.connect(on_completed)
        service.error_occurred.connect(
            lambda message, turn_id, generation: errors.append(
                (message, turn_id, generation)
            )
        )
        try:
            for turn_id in range(3):
                self.assertTrue(
                    service.speak(
                        f"Obsolete response {turn_id}.",
                        "Kore",
                        1.0,
                        turn_id=turn_id,
                    )
                )
                self.assertTrue(
                    interactions.stream_created[turn_id].wait(timeout=2.0)
                )
                stream = interactions.blocking_streams[turn_id]
                self.assertTrue(stream.started.wait(timeout=2.0))
                service.cancel()
                self.assertTrue(stream.closed)

            self.assertTrue(
                service.speak("Current response.", "Kore", 1.0, turn_id=3)
            )
            self.assertTrue(
                _wait_for(self.application, completed_event.is_set, timeout=3.0),
                errors,
            )
            self.assertEqual(completed, [3])
            self.assertEqual(audio_turns, [3])
            self.assertTrue(all(stream.closed for stream in interactions.blocking_streams))
            self.assertEqual(len(clients), 4)
            self.assertTrue(all(client.closed for client in clients))
            self.assertLessEqual(
                len(service._executor._threads),
                1,
            )
        finally:
            service.shutdown()


class _BlockingSpeechStream:
    def __init__(self) -> None:
        self.started = Event()
        self._release = Event()
        self._yielded = False
        self.closed = False
        with wave.open(BytesIO(_wav_bytes()), "rb") as wav_file:
            pcm = wav_file.readframes(wav_file.getnframes())
        self._event = SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(
                type="audio",
                data=base64.b64encode(pcm).decode("ascii"),
            ),
        )

    def __iter__(self) -> _BlockingSpeechStream:
        return self

    def __next__(self) -> object:
        if self._yielded:
            raise StopIteration
        self.started.set()
        self._release.wait(timeout=5.0)
        self._yielded = True
        return self._event

    def close(self) -> None:
        self.closed = True
        self._release.set()


class _InterruptibleInteractions:
    def __init__(self) -> None:
        self.blocking_streams: list[_BlockingSpeechStream] = []
        self.stream_created = [Event(), Event(), Event()]
        with wave.open(BytesIO(_wav_bytes()), "rb") as wav_file:
            pcm = wav_file.readframes(wav_file.getnframes())
        self._audio_event = SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(
                type="audio",
                data=base64.b64encode(pcm).decode("ascii"),
            ),
        )

    def create(self, **request: object) -> object:
        del request
        if len(self.blocking_streams) < 3:
            stream = _BlockingSpeechStream()
            self.blocking_streams.append(stream)
            self.stream_created[len(self.blocking_streams) - 1].set()
            return stream
        return [self._audio_event]


def _wait_for(
    application: QApplication,
    predicate: Callable[[], bool],
    timeout: float,
) -> bool:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        application.processEvents()
        if predicate():
            return True
        sleep(0.01)
    application.processEvents()
    return predicate()


if __name__ == "__main__":
    unittest.main()
