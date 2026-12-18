from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from queue import Empty, Queue
from threading import Event
from time import monotonic, sleep, time
import unittest

import numpy as np
from PySide6.QtWidgets import QApplication

from audio.transcription import TranscriptBuffer, TranscriptSegment, TranscriptionService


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
class _FakeSegment:
    start: float
    text: str


@dataclass
class _FakeInfo:
    language: str


class _FakeWhisperModel:
    def __init__(self) -> None:
        self.calls = 0

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        language: str | None,
        beam_size: int,
        vad_filter: bool,
        vad_parameters: dict[str, int],
        condition_on_previous_text: bool,
    ) -> tuple[list[_FakeSegment], _FakeInfo]:
        del audio, language, beam_size, vad_filter, vad_parameters
        del condition_on_previous_text
        self.calls += 1
        if self.calls % 2:
            return [_FakeSegment(start=0.2, text="Hello from class.")], _FakeInfo(
                language="en"
            )
        return [_FakeSegment(start=0.3, text="سلام کلاس.")], _FakeInfo(
            language="fa"
        )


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


class TranscriptionServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.application = QApplication.instance() or QApplication([])

    def test_detects_language_switch_and_can_restart_capture(self) -> None:
        source = _FakeAudioSource()
        model = _FakeWhisperModel()
        service = TranscriptionService(source, model_factory=lambda: model)
        segments: list[TranscriptSegment] = []
        model_ready = Event()
        stopped = Event()
        service.segment_ready.connect(
            lambda segment: segments.append(segment)
            if isinstance(segment, TranscriptSegment)
            else None
        )
        service.model_ready.connect(model_ready.set)

        def capture_stopped_status(status: str, detail: str) -> None:
            del detail
            if status == "Stopped":
                stopped.set()

        service.status_changed.connect(capture_stopped_status)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(model_ready.is_set))

            for expected_language, expected_text in (
                ("English", "Hello from class."),
                ("Persian (فارسی)", "سلام کلاس."),
            ):
                service.start_capture(16_000)
                source.chunks.put(
                    (np.full(80_000, 0.1, dtype=np.float32), time())
                )
                self.assertTrue(
                    self._wait_until(
                        lambda: len(segments) >= (
                            1 if expected_language == "English" else 2
                        )
                    )
                )
                self.assertEqual(segments[-1].language, expected_language)
                self.assertEqual(segments[-1].text, expected_text)
                self.assertIsNotNone(segments[-1].timestamp.tzinfo)
                if expected_language == "English":
                    service.stop_capture()
                    self.assertTrue(self._wait_until(stopped.is_set))
                    stopped.clear()

            service.stop_capture()
            self.assertEqual(model.calls, 2)
            self.assertEqual(len(service.get_recent_transcript()), 2)
        finally:
            service.shutdown()
            service._thread.join(timeout=2)

    def test_model_load_errors_are_reported(self) -> None:
        source = _FakeAudioSource()
        service = TranscriptionService(
            source,
            model_factory=lambda: (_ for _ in ()).throw(RuntimeError("model load")),
        )
        errors: list[str] = []
        service.error_occurred.connect(errors.append)

        try:
            service.prepare()
            self.assertTrue(self._wait_until(lambda: bool(errors)))
            self.assertIn("model load", errors[0])
            self.assertIn("internet access", errors[0])
        finally:
            service.shutdown()
            service._thread.join(timeout=2)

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
