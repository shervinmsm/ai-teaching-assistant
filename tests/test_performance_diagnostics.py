from __future__ import annotations

import os
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
import unittest
from unittest.mock import patch

import numpy as np
import sounddevice as sd

from audio.capture import AudioCapture
from diagnostics.performance import PerformanceDiagnostics


class PerformanceDiagnosticsTests(unittest.TestCase):
    def test_audio_capture_callback_records_queue_drops_and_status(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=False,
            )
            capture = AudioCapture(device_index=0, diagnostics=diagnostics)
            capture._chunks = Queue(maxsize=1)
            diagnostics.set_enabled(True)
            try:
                audio = np.ones((32, 1), dtype=np.float32)
                capture._audio_callback(
                    audio,
                    32,
                    None,
                    cast(
                        sd.CallbackFlags,
                        SimpleNamespace(input_overflow=True),
                    ),
                )
                capture._audio_callback(
                    audio,
                    32,
                    None,
                    cast(
                        sd.CallbackFlags,
                        SimpleNamespace(input_overflow=False),
                    ),
                )

                snapshot = diagnostics.snapshot()
                self.assertEqual(capture.dropped_chunks, 1)
                self.assertEqual(snapshot["values"]["capture_queue_depth"], 1.0)
                self.assertEqual(snapshot["values"]["audio_dropped_chunks"], 1.0)
                self.assertGreaterEqual(snapshot["values"]["audio_callback_ms"], 0)
                self.assertEqual(snapshot["counters"]["portaudio_input_overruns"], 1)
            finally:
                diagnostics.close()

    def test_records_only_aggregate_metrics_and_portaudio_overruns(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=False,
            )
            try:
                diagnostics.record("transcription_latency_ms", 123.0)
                self.assertFalse(diagnostics.snapshot()["enabled"])

                diagnostics.set_enabled(True)
                diagnostics.record_capture_callback(
                    2.5,
                    SimpleNamespace(input_overflow=True),
                    queue_depth=3,
                    dropped_chunks=1,
                    captured_at=100.0,
                )
                diagnostics.task_delta("document_search", 1)

                snapshot = diagnostics.snapshot()
                self.assertEqual(snapshot["values"]["audio_callback_ms"], 2.5)
                self.assertEqual(snapshot["values"]["capture_queue_depth"], 3.0)
                self.assertEqual(snapshot["counters"]["portaudio_input_overruns"], 1)
                self.assertEqual(
                    snapshot["counters"]["pending_document_searches"],
                    1,
                )
                self.assertNotIn("conversation", str(snapshot).lower())
            finally:
                diagnostics.close()

    def test_disabling_diagnostics_clears_and_stops_metric_collection(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=True,
            )
            try:
                diagnostics.record("gemini_request_ms", 250.0)
                diagnostics.set_enabled(False)
                diagnostics.record("gemini_request_ms", 500.0)

                self.assertEqual(diagnostics.snapshot(), {"enabled": False})

                diagnostics.set_enabled(True)
                self.assertNotIn("gemini_request_ms", diagnostics.snapshot()["values"])
            finally:
                diagnostics.close()

    def test_records_assistant_stream_first_chunk_chunks_and_characters(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=True,
            )
            try:
                diagnostics.record_assistant_stream(
                    first_chunk_ms=125.5,
                    chunk_count=3,
                    character_count=42,
                )

                snapshot = diagnostics.snapshot()
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_first_chunk_ms"],
                    125.5,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_chunk_count"],
                    3.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_response_characters"],
                    42.0,
                )
            finally:
                diagnostics.close()

    def test_records_incremental_answer_and_tts_milestones(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=True,
            )
            try:
                diagnostics.record_assistant_sentence(first_sentence_ms=812.5)
                diagnostics.record_assistant_answer_complete(4_250.0)
                diagnostics.record_tts_first_request(930.0)
                diagnostics.record_tts_first_audio(1_175.0)
                diagnostics.record_tts_first_playback(1_350.0)

                values = diagnostics.snapshot()["values"]
                self.assertEqual(
                    values["gemini_assistant_first_sentence_ms"],
                    812.5,
                )
                self.assertEqual(
                    values["gemini_assistant_answer_complete_ms"],
                    4250.0,
                )
                self.assertEqual(values["gemini_tts_first_request_ms"], 930.0)
                self.assertEqual(values["gemini_tts_first_audio_ms"], 1175.0)
                self.assertEqual(values["gemini_tts_first_playback_ms"], 1350.0)
            finally:
                diagnostics.close()

    def test_records_sanitized_assistant_failure_diagnostics(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=True,
            )
            try:
                cause = TimeoutError("The read operation timed out")
                with patch.dict(
                    os.environ,
                    {"GEMINI_API_KEY": "environment-key"},
                ):
                    error = RuntimeError(
                        "authorization=Bearer secret-token "
                        "x-goog-api-key=secret-key "
                        "GEMINI_API_KEY=environment-key "
                        "sensitive user content"
                    )
                    error.__cause__ = cause
                    diagnostics.record_assistant_failure(
                        error,
                        duration_ms=91_234.5,
                        request_id=27,
                        sensitive_values=("sensitive user content",),
                    )

                snapshot = diagnostics.snapshot()
                failure = snapshot["assistant_failure"]
                self.assertEqual(failure["duration_ms"], 91_234.5)
                self.assertEqual(failure["request_id"], 27)
                self.assertEqual(failure["category"], "read_timeout")
                self.assertEqual(
                    failure["original_exception_type"],
                    "builtins.TimeoutError",
                )
                self.assertEqual(
                    failure["original_exception_message"],
                    "The read operation timed out",
                )
                self.assertEqual(
                    [entry["type"] for entry in failure["cause_chain"]],
                    [
                        "builtins.RuntimeError",
                        "builtins.TimeoutError",
                    ],
                )
                self.assertEqual(
                    snapshot["counters"]["gemini_assistant_failure_read_timeout"],
                    1,
                )
                serialized = str(snapshot)
                self.assertNotIn("secret-token", serialized)
                self.assertNotIn("secret-key", serialized)
                self.assertNotIn("environment-key", serialized)
                self.assertNotIn("sensitive user content", serialized)
            finally:
                diagnostics.close()

    def test_records_aggregate_assistant_context_metrics(self) -> None:
        with TemporaryDirectory() as temporary:
            diagnostics = PerformanceDiagnostics(
                Path(temporary) / "performance.log",
                enabled=True,
            )
            try:
                diagnostics.record_assistant_context(
                    estimated_input_tokens_before=800,
                    estimated_input_tokens=400,
                    history_characters=350,
                    pdf_context_characters=900,
                    prompt_characters=1_600,
                    retrieved_passage_count=5,
                    retained_passage_count=5,
                    passage_character_limit=1_200,
                )

                snapshot = diagnostics.snapshot()
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_estimated_input_tokens_before"],
                    800.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_estimated_input_tokens"],
                    400.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_history_characters"],
                    350.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_pdf_characters"],
                    900.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_prompt_characters"],
                    1_600.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_passage_character_limit"],
                    1_200.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_retrieved_passages"],
                    5.0,
                )
                self.assertEqual(
                    snapshot["values"]["gemini_assistant_retained_passages"],
                    5.0,
                )
            finally:
                diagnostics.close()


if __name__ == "__main__":
    unittest.main()
