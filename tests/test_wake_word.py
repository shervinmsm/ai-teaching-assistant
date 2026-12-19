from __future__ import annotations

import json
from collections.abc import Callable
from queue import Queue
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic, sleep
from typing import cast
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import sounddevice as sd

from audio.capture import AudioCapture
from audio.manager import AudioManager, _AudioWorker
from audio.wake_word import (
    LocalWakeWordDetector,
    QuestionVoiceActivityDetector,
    VOSK_MODEL_NAME,
    WakeWordError,
    WakeWordDetector,
    WakeWordService,
    _safe_extract_model,
)


class _FakeRecognizer:
    def __init__(self, results: list[str]) -> None:
        self.results = results

    def AcceptWaveform(self, data: bytes) -> bool:
        self.assert_audio = data
        return True

    def Result(self) -> str:
        return json.dumps({"text": self.results.pop(0)})

    def PartialResult(self) -> str:
        return json.dumps({"partial": ""})


class _PartialRecognizer:
    def __init__(self, partial_results: list[str]) -> None:
        self.partial_results = partial_results

    def AcceptWaveform(self, data: bytes) -> bool:
        del data
        return False

    def Result(self) -> str:
        return json.dumps({"text": ""})

    def PartialResult(self) -> str:
        return json.dumps({"partial": self.partial_results.pop(0)})


class _FakeDetector:
    def __init__(self, detected: Event) -> None:
        self.detected = detected

    def process_chunk(self, samples: np.ndarray) -> bool:
        del samples
        self.detected.set()
        return True


def _ignore_callback(*arguments: object) -> None:
    del arguments


class WakeWordTests(unittest.TestCase):
    def test_question_vad_captures_speech_until_configured_silence(self) -> None:
        current_time = [0.0]
        vad = QuestionVoiceActivityDetector(
            sample_rate=16_000,
            silence_timeout_seconds=0.8,
            clock=lambda: current_time[0],
        )
        silence = np.zeros(1_600, dtype=np.float32)
        speech = np.full(1_600, 0.1, dtype=np.float32)

        self.assertEqual(vad.process_chunk(silence), (False, None))
        current_time[0] = 0.1
        self.assertEqual(vad.process_chunk(speech), (False, None))
        current_time[0] = 0.2
        self.assertEqual(vad.process_chunk(speech), (False, None))
        current_time[0] = 0.3
        self.assertEqual(vad.process_chunk(speech), (True, None))
        for timestamp in (0.4, 0.5, 0.6):
            current_time[0] = timestamp
            self.assertEqual(vad.process_chunk(speech), (False, None))
        current_time[0] = 0.7
        self.assertEqual(vad.process_chunk(silence), (False, None))
        current_time[0] = 1.3
        self.assertIsNone(vad.process_chunk(silence)[1])
        current_time[0] = 1.41
        completed = vad.process_chunk(silence)[1]

        self.assertIsNotNone(completed)
        assert completed is not None
        self.assertGreaterEqual(completed.size, speech.size * 4)

    def test_question_vad_calibrates_background_noise_before_detecting_speech(self) -> None:
        current_time = [0.0]
        vad = QuestionVoiceActivityDetector(
            sample_rate=16_000,
            silence_timeout_seconds=0.8,
            clock=lambda: current_time[0],
        )
        background_noise = np.full(1_600, 0.01, dtype=np.float32)

        for timestamp in (0.0, 0.1, 0.2, 0.3):
            current_time[0] = timestamp
            speech_started, completed = vad.process_chunk(background_noise)
            self.assertFalse(speech_started)
            self.assertIsNone(completed)

    def test_question_vad_drops_silence_only_utterances(self) -> None:
        current_time = [0.0]
        vad = QuestionVoiceActivityDetector(
            sample_rate=16_000,
            silence_timeout_seconds=0.8,
            clock=lambda: current_time[0],
        )
        current_time[0] = 10.1

        speech_started, completed = vad.process_chunk(
            np.zeros(1_600, dtype=np.float32)
        )

        self.assertFalse(speech_started)
        self.assertIsNone(completed)

    def test_only_exact_wake_phrase_matches_and_cooldown_suppresses_repeats(self) -> None:
        current_time = [10.0]
        recognizer = _FakeRecognizer(
            ["Gemini, speak.", "gemini please speak", "gemini speak"]
        )
        detector = LocalWakeWordDetector(
            recognizer,
            cooldown_seconds=4.0,
            clock=lambda: current_time[0],
        )
        audio = np.zeros(1_024, dtype=np.float32)

        self.assertTrue(detector.process_chunk(audio))
        current_time[0] = 11.0
        self.assertFalse(detector.process_chunk(audio))
        self.assertFalse(detector.process_chunk(audio))
        current_time[0] = 14.1
        recognizer.results.append("Gemini, speak.")
        self.assertTrue(detector.process_chunk(audio))

    def test_stable_partial_phrase_activates_without_waiting_for_silence(self) -> None:
        current_time = [1.0]
        recognizer = _PartialRecognizer(
            ["", "gemini speak", "gemini speak", "gemini speak", "gemini speak now"]
        )
        detector = LocalWakeWordDetector(
            recognizer,
            cooldown_seconds=4.0,
            clock=lambda: current_time[0],
        )
        audio = np.zeros(1_024, dtype=np.float32)

        self.assertFalse(detector.process_chunk(audio))
        current_time[0] = 1.1
        self.assertFalse(detector.process_chunk(audio))
        current_time[0] = 1.25
        self.assertFalse(detector.process_chunk(audio))
        current_time[0] = 1.41
        self.assertTrue(detector.process_chunk(audio))
        self.assertFalse(detector.process_chunk(audio))

    def test_capture_callback_fans_out_chunk_without_consuming_transcription_queue(self) -> None:
        chunks: list[tuple[np.ndarray, float]] = []
        capture = AudioCapture(
            device_index=0,
            on_chunk=lambda samples, timestamp: chunks.append((samples, timestamp)),
        )
        capture._audio_callback(
            np.ones((32, 1), dtype=np.float32),
            32,
            None,
            cast(sd.CallbackFlags, None),
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0][0].shape, (32,))
        self.assertIsNotNone(capture.get_timestamped_chunk())

    def test_audio_manager_subscriber_queues_receive_independent_chunks(self) -> None:
        manager = AudioManager.__new__(AudioManager)
        manager._capture_subscribers_lock = Lock()
        first = Queue(maxsize=2)
        second = Queue(maxsize=2)
        manager._capture_subscribers = {first, second}
        samples = np.ones(8, dtype=np.float32)

        manager._publish_capture_chunk(samples, 12.5)

        first_samples, first_timestamp = first.get_nowait()
        second_samples, second_timestamp = second.get_nowait()
        self.assertEqual(first_timestamp, 12.5)
        self.assertEqual(second_timestamp, 12.5)
        self.assertIsNot(first_samples, second_samples)
        np.testing.assert_array_equal(first_samples, samples)
        np.testing.assert_array_equal(second_samples, samples)

    def test_capture_start_reuses_an_active_stream(self) -> None:
        class RunningCapture:
            is_running = True
            sample_rate = 16_000

        worker = _AudioWorker(
            Queue(),
            Queue(),
            Event(),
            Event(),
            _ignore_callback,
            _ignore_callback,
            _ignore_callback,
        )
        worker._capture = cast(AudioCapture, RunningCapture())
        worker._capture_requested = True

        with patch("audio.manager.AudioCapture") as capture_factory:
            self.assertTrue(worker._start_capture(0))

        capture_factory.assert_not_called()

    def test_model_archive_extracts_expected_folder_and_rejects_traversal(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "model.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for directory in ("am", "conf", "graph"):
                    archive.writestr(f"{VOSK_MODEL_NAME}/{directory}/placeholder", "")

            model_path = _safe_extract_model(archive_path, root / "extracted")
            self.assertEqual(model_path.name, VOSK_MODEL_NAME)
            self.assertTrue((model_path / "am").is_dir())
            self.assertTrue((model_path / "conf").is_dir())
            self.assertTrue((model_path / "graph").is_dir())

            unsafe_archive = root / "unsafe.zip"
            with zipfile.ZipFile(unsafe_archive, "w") as archive:
                archive.writestr(f"{VOSK_MODEL_NAME}/../outside", "bad")
            with self.assertRaises(WakeWordError):
                _safe_extract_model(unsafe_archive, root / "unsafe-extracted")

    def test_service_processes_shared_queue_and_can_be_disabled(self) -> None:
        activated = Event()
        audio_queue: Queue[tuple[np.ndarray, float]] = Queue(maxsize=4)

        def load_model(status_callback: Callable[[str], None]) -> object:
            status_callback("Model ready")
            return object()

        def make_detector(
            model: object,
            sample_rate: int,
            cooldown_seconds: float,
        ) -> _FakeDetector:
            del model, sample_rate, cooldown_seconds
            return _FakeDetector(activated)

        service = WakeWordService(
            model_loader=load_model,
            detector_factory=make_detector,
        )
        try:
            service.enable(audio_queue)
            service.set_capture_state(True, 16_000)
            worker = service._thread
            service.enable(audio_queue)
            self.assertIs(service._thread, worker)
            audio_queue.put((np.zeros(1_024, dtype=np.float32), 1.0))
            deadline = monotonic() + 2.0
            while not activated.is_set() and monotonic() < deadline:
                sleep(0.01)
            self.assertTrue(activated.is_set())
            service.manual_activate()
            with service._lock:
                self.assertEqual(service._turn_generation, 1)

            service.disable()
            self.assertFalse(service.enabled)
        finally:
            service.shutdown()

    def test_service_detects_interrupt_while_previous_turn_is_processing(self) -> None:
        first_activation = Event()
        second_activation = Event()
        processed_chunks = [0]
        audio_queue: Queue[tuple[np.ndarray, float]] = Queue(maxsize=4)

        def load_model(status_callback: Callable[[str], None]) -> object:
            del status_callback
            return object()

        def make_detector(
            model: object,
            sample_rate: int,
            cooldown_seconds: float,
        ) -> WakeWordDetector:
            del model, sample_rate, cooldown_seconds

            class InterruptDetector:
                def process_chunk(self, samples: np.ndarray) -> bool:
                    del samples
                    processed_chunks[0] += 1
                    if processed_chunks[0] == 1:
                        first_activation.set()
                    elif processed_chunks[0] == 2:
                        second_activation.set()
                    return True

            return InterruptDetector()

        service = WakeWordService(
            model_loader=load_model,
            detector_factory=make_detector,
        )

        def wait_for_turn_generation(expected: int) -> bool:
            deadline = monotonic() + 2.0
            while monotonic() < deadline:
                with service._lock:
                    if service._turn_generation >= expected:
                        return True
                sleep(0.01)
            return False

        try:
            service.enable(audio_queue)
            service.set_capture_state(True, 16_000)
            audio_queue.put((np.zeros(1_024, dtype=np.float32), 1.0))
            self.assertTrue(first_activation.wait(timeout=2.0))
            self.assertTrue(wait_for_turn_generation(1))
            with service._lock:
                self.assertEqual(service._turn_generation, 1)
                service._question_mode = False
                service._question_recorder = None
                service._turn_in_progress = True
            sleep(0.3)
            audio_queue.put((np.zeros(1_024, dtype=np.float32), 2.0))

            self.assertTrue(second_activation.wait(timeout=2.0))
            self.assertTrue(wait_for_turn_generation(2))
            with service._lock:
                self.assertEqual(service._turn_generation, 2)
        finally:
            service.shutdown()

    def test_service_suppresses_wake_detection_without_capture_and_recovers(self) -> None:
        activated = Event()
        audio_queue: Queue[tuple[np.ndarray, float]] = Queue(maxsize=4)

        def load_model(status_callback: Callable[[str], None]) -> object:
            del status_callback
            return object()

        def make_detector(
            model: object,
            sample_rate: int,
            cooldown_seconds: float,
        ) -> _FakeDetector:
            del model, sample_rate, cooldown_seconds
            return _FakeDetector(activated)

        service = WakeWordService(
            model_loader=load_model,
            detector_factory=make_detector,
        )
        try:
            service.enable(audio_queue)
            service.set_capture_state(False)
            audio_queue.put((np.zeros(1_024, dtype=np.float32), 1.0))
            sleep(0.1)
            self.assertFalse(activated.is_set())

            service.set_capture_state(True, 16_000)
            audio_queue.put((np.zeros(1_024, dtype=np.float32), 2.0))
            self.assertTrue(activated.wait(timeout=2.0))
        finally:
            service.shutdown()


if __name__ == "__main__":
    unittest.main()
