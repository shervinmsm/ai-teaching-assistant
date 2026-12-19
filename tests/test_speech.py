from __future__ import annotations

import base64
from io import BytesIO
import wave
from types import SimpleNamespace
import unittest

import numpy as np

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
    def __init__(self) -> None:
        self.interactions = _FakeInteractions()
        self.closed = False

    def close(self) -> None:
        self.closed = True


class GeminiSpeechTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
