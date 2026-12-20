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
