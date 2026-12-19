"""Coordinate audio streams on a dedicated Qt worker thread."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import pi
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, QTimer, Signal, Slot

from audio.capture import AudioCapture, DEFAULT_SAMPLE_RATE
from audio.devices import AudioDevices, query_audio_devices
from audio.playback import (
    AudioPlayback,
    MAX_AUDIO_CHUNK_SECONDS,
    MAX_QUEUED_CHUNKS,
)
from diagnostics.performance import PerformanceDiagnostics

MAX_PENDING_COMMANDS = 64
MAX_CAPTURE_SUBSCRIBER_CHUNKS = 64


@dataclass(frozen=True)
class _AudioQueueItem:
    audio: np.ndarray | None
    sample_rate: int
    turn_id: int
    generation: int
    end_of_stream: bool = False


class _UiEventPublisher:
    """Forward worker updates through a thread-safe UI event queue."""

    def __init__(
        self,
        publish: Callable[..., None],
        event_name: str,
    ) -> None:
        self._publish = publish
        self._event_name = event_name

    def emit(self, *arguments: object) -> None:
        self._publish(self._event_name, *arguments)


class _AudioWorker:
    def __init__(
        self,
        audio_queue: Queue[_AudioQueueItem],
        commands: Queue[tuple[str, tuple[object, ...]]],
        wake_event: Event,
        shutdown_event: Event,
        publish_event: Callable[..., None],
        publish_level: Callable[[str, float], None],
        publish_capture_chunk: Callable[[np.ndarray, float], None],
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        self._audio_queue = audio_queue
        self._commands = commands
        self._wake_event = wake_event
        self._shutdown_event = shutdown_event
        self._playback_finished_event = Event()
        self._publish_level = publish_level
        self._publish_capture_chunk = publish_capture_chunk
        self._diagnostics = diagnostics
        self.devices_ready = _UiEventPublisher(publish_event, "devices_ready")
        self.capture_buffer_changed = _UiEventPublisher(
            publish_event,
            "capture_buffer_changed",
        )
        self.capture_state_changed = _UiEventPublisher(
            publish_event,
            "capture_state_changed",
        )
        self.playback_state_changed = _UiEventPublisher(
            publish_event,
            "playback_state_changed",
        )
        self.playback_finished = _UiEventPublisher(
            publish_event,
            "playback_finished",
        )
        self.error_occurred = _UiEventPublisher(publish_event, "error_occurred")
        self.input_selection_rejected = _UiEventPublisher(
            publish_event,
            "input_selection_rejected",
        )
        self.output_selection_rejected = _UiEventPublisher(
            publish_event,
            "output_selection_rejected",
        )
        self._devices = AudioDevices((), (), None, None)
        self._input_device: int | None = None
        self._output_device: int | None = None
        self._capture: AudioCapture | None = None
        self._playback: AudioPlayback | None = None
        self._playback_turn_id = -1
        self._playback_generation = -1
        self._latest_turn_id = -1
        self._latest_generation = -1
        self._capture_requested = False
        self._resume_capture_after_playback = False

    def run(self) -> None:
        self.refresh_devices()
        while not self._shutdown_event.is_set():
            self._wake_event.wait(0.1)
            self._wake_event.clear()
            self._process_commands()
            self.drain_audio_queue()
            if self._playback_finished_event.is_set():
                self._playback_finished_event.clear()
                self._on_playback_finished()
            self._check_streams()
        self.shutdown()

    def _process_commands(self) -> None:
        while True:
            try:
                command, arguments = self._commands.get_nowait()
            except Empty:
                return

            try:
                if command == "refresh":
                    self.refresh_devices()
                elif command == "select_input":
                    self.select_input_device(arguments[0])
                elif command == "select_output":
                    self.select_output_device(arguments[0])
                elif command == "start_capture":
                    self.start_capture()
                elif command == "stop_capture":
                    self.stop_capture()
                elif command == "test_tone":
                    self.play_test_tone()
                elif command == "stop_playback":
                    self.stop_playback()
            except (sd.PortAudioError, ValueError, RuntimeError) as error:
                self.error_occurred.emit(f"Audio command failed: {error}")
            finally:
                if self._diagnostics is not None:
                    self._diagnostics.task_delta("audio_command", -1)

    def refresh_devices(self) -> None:
        try:
            self._devices = query_audio_devices()
        except sd.PortAudioError as error:
            self._devices = AudioDevices((), (), None, None)
            self._stop_capture()
            self._close_playback()
            self._input_device = None
            self._output_device = None
            self.error_occurred.emit(f"Could not query audio devices: {error}")
            self.devices_ready.emit(self._devices)
            return

        input_indices = {device.index for device in self._devices.inputs}
        output_indices = {device.index for device in self._devices.outputs}

        if self._capture is not None and self._input_device not in input_indices:
            self._stop_capture(keep_requested=True)
            self._input_device = None
            self.error_occurred.emit("The active input device is no longer available.")
        if self._playback is not None and self._output_device not in output_indices:
            self._close_playback()
            self._output_device = None
            self.error_occurred.emit("The active output device is no longer available.")
            self._resume_capture()

        self.devices_ready.emit(self._devices)

    def select_input_device(self, device_index: object) -> None:
        if device_index is None:
            self._resume_capture_after_playback = False
            if self._capture is not None:
                self._stop_capture()
            else:
                self._capture_requested = False
                self._resume_capture_after_playback = False
                self.capture_state_changed.emit(False, 0, False)
            self._input_device = None
            return

        if not isinstance(device_index, int) or device_index not in {
            device.index for device in self._devices.inputs
        }:
            self.error_occurred.emit("The selected input device is unavailable.")
            self.input_selection_rejected.emit(self._input_device)
            return

        if device_index == self._input_device:
            return

        previous_device = self._input_device
        was_requested = self._capture_requested
        if self._capture is not None:
            self._stop_capture(keep_requested=True)
        self._input_device = device_index

        if was_requested:
            if self._playback is not None and self._playback.is_playing:
                self._resume_capture_after_playback = True
            elif not self._start_capture(device_index) and previous_device is not None:
                self._input_device = previous_device
                self._capture_requested = True
                self.input_selection_rejected.emit(previous_device)
                self._start_capture(previous_device)

    def select_output_device(self, device_index: object) -> None:
        if device_index is None:
            if self._playback is not None:
                self._close_playback()
                self._resume_capture()
            self._output_device = None
            return

        if not isinstance(device_index, int) or device_index not in {
            device.index for device in self._devices.outputs
        }:
            self.error_occurred.emit("The selected output device is unavailable.")
            self.output_selection_rejected.emit(self._output_device)
            return

        if device_index == self._output_device:
            return

        if self._playback is not None:
            self._close_playback()
            self._resume_capture()
        self._output_device = device_index

    def start_capture(self) -> None:
        self._capture_requested = True
        self._start_capture(self._input_device)

    def stop_capture(self) -> None:
        self._resume_capture_after_playback = False
        self._stop_capture()

    def play_test_tone(self) -> None:
        playback = self._ensure_playback()
        if playback is None:
            return

        duration = 0.8
        frame_count = int(playback.sample_rate * duration)
        times = np.arange(frame_count, dtype=np.float32) / playback.sample_rate
        tone = 0.15 * np.sin(2 * pi * 440 * times)
        fade_frames = min(int(playback.sample_rate * 0.02), frame_count // 2)
        if fade_frames:
            fade = np.linspace(0.0, 1.0, fade_frames, dtype=np.float32)
            tone[:fade_frames] *= fade
            tone[-fade_frames:] *= fade[::-1]
        self._queue_audio(tone.astype(np.float32), playback.sample_rate)

    def drain_audio_queue(self) -> None:
        while True:
            try:
                item = self._audio_queue.get_nowait()
            except Empty:
                if self._diagnostics is not None:
                    self._diagnostics.record("playback_input_queue_depth", 0)
                return
            if item.end_of_stream:
                if (
                    item.turn_id == self._playback_turn_id
                    and item.generation == self._playback_generation
                    and self._playback is not None
                ):
                    self._playback.end_audio_stream()
                continue
            if item.turn_id >= 0 and item.generation >= 0:
                identity = (item.turn_id, item.generation)
                latest_identity = (
                    self._latest_turn_id,
                    self._latest_generation,
                )
                if identity < latest_identity:
                    continue
                self._latest_turn_id = item.turn_id
                self._latest_generation = item.generation
                self._playback_turn_id = item.turn_id
                self._playback_generation = item.generation
            else:
                self._playback_turn_id = -1
                self._playback_generation = -1
            audio = item.audio
            rate = item.sample_rate
            if audio is None:
                continue
            playback = self._ensure_playback()
            if playback is None:
                continue
            self._queue_audio(audio, rate)

    def stop_playback(self) -> None:
        self._close_playback()
        while True:
            try:
                self._audio_queue.get_nowait()
            except Empty:
                break
        self._resume_capture()

    def shutdown(self) -> None:
        self._resume_capture_after_playback = False
        self._stop_capture()
        self._close_playback()

    def _check_streams(self) -> None:
        if self._capture is not None:
            try:
                capture_running = self._capture.is_running
            except sd.PortAudioError as error:
                capture_running = False
                self.error_occurred.emit(f"Input device became unavailable: {error}")
            if not capture_running:
                self._stop_capture()
                self.error_occurred.emit(
                    "Input capture stopped unexpectedly. Check the selected device."
                )
        if self._playback is not None:
            try:
                playback_running = self._playback.is_running
            except sd.PortAudioError as error:
                playback_running = False
                self.error_occurred.emit(f"Output device became unavailable: {error}")
            if not playback_running:
                self._close_playback()
                self.error_occurred.emit(
                    "Output playback stopped unexpectedly. Check the selected device."
                )
                self._resume_capture()

    def _start_capture(self, device_index: int | None) -> bool:
        if device_index is None:
            self._capture_requested = False
            self.capture_state_changed.emit(False, 0, False)
            self.error_occurred.emit("Select an available input device first.")
            return False
        if self._capture is not None and self._capture.is_running:
            self.capture_state_changed.emit(
                True,
                self._capture.sample_rate,
                self._capture_requested,
            )
            return True
        if self._playback is not None and self._playback.is_playing:
            self._capture_requested = True
            self._resume_capture_after_playback = True
            self.capture_state_changed.emit(False, 0, True)
            return True

        capture = AudioCapture(
            device_index,
            sample_rate=DEFAULT_SAMPLE_RATE,
            on_level=lambda level: self._publish_level(
                "input_level_changed",
                float(level),
            ),
            on_chunk=self._publish_capture_chunk,
            diagnostics=self._diagnostics,
        )
        try:
            actual_rate = capture.start()
        except (sd.PortAudioError, ValueError) as error:
            capture.stop()
            self._capture_requested = False
            self.capture_state_changed.emit(False, 0, False)
            self.error_occurred.emit(f"Could not start input capture: {error}")
            return False

        self._capture = capture
        self.capture_buffer_changed.emit(capture)
        self.capture_state_changed.emit(True, actual_rate, self._capture_requested)
        return True

    def _stop_capture(self, keep_requested: bool = False) -> None:
        capture = self._capture
        self._capture = None
        if not keep_requested:
            self._capture_requested = False
        if capture is not None:
            try:
                capture.stop()
            except sd.PortAudioError as error:
                self.error_occurred.emit(f"Could not close input stream: {error}")
            self.capture_buffer_changed.emit(None)
        self.capture_state_changed.emit(
            False,
            0,
            self._capture_requested,
        )

    def _ensure_playback(self) -> AudioPlayback | None:
        if self._output_device is None:
            self.error_occurred.emit("Select an available output device first.")
            return None
        if self._playback is not None:
            return self._playback

        if self._capture is not None:
            self._resume_capture_after_playback = self._capture_requested
            self._stop_capture(keep_requested=True)

        playback = AudioPlayback(
            self._output_device,
            on_level=lambda level: self._publish_level(
                "output_level_changed",
                float(level),
            ),
            on_finished=self._signal_playback_finished,
            on_error=lambda message: self.error_occurred.emit(message),
        )
        try:
            playback.start()
        except (sd.PortAudioError, ValueError) as error:
            self.error_occurred.emit(f"Could not start output playback: {error}")
            self._resume_capture()
            return None

        self._playback = playback
        return playback

    def _queue_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        playback = self._playback
        if playback is None:
            return
        try:
            queued = playback.queue_audio(samples, sample_rate)
        except (sd.PortAudioError, ValueError) as error:
            self.error_occurred.emit(f"Could not queue audio for playback: {error}")
            self._close_playback()
            self._resume_capture()
            return
        if queued and playback.is_playing:
            self.playback_state_changed.emit(True)

    def _on_playback_finished(self) -> None:
        if self._playback is not None and self._playback.is_playing:
            return
        turn_id = self._playback_turn_id
        generation = self._playback_generation
        self._close_playback()
        self._resume_capture()
        self.playback_finished.emit(turn_id, generation)

    def _signal_playback_finished(self) -> None:
        self._playback_finished_event.set()
        self._wake_event.set()

    def _close_playback(self) -> None:
        playback = self._playback
        self._playback = None
        if playback is not None:
            try:
                playback.stop(notify_finished=False)
            except sd.PortAudioError as error:
                self.error_occurred.emit(f"Could not close output stream: {error}")
        self.playback_state_changed.emit(False)
        self._publish_level("output_level_changed", 0.0)

    def _resume_capture(self) -> None:
        if not self._resume_capture_after_playback:
            return
        self._resume_capture_after_playback = False
        if self._capture_requested:
            self._start_capture(self._input_device)


class AudioManager(QObject):
    """Thread-safe facade for audio streams on a dedicated Python thread."""

    devices_ready = Signal(object)
    capture_state_changed = Signal(bool, int, bool)
    playback_state_changed = Signal(bool)
    playback_finished = Signal(int, int)
    input_level_changed = Signal(float)
    output_level_changed = Signal(float)
    error_occurred = Signal(str)
    input_selection_rejected = Signal(object)
    output_selection_rejected = Signal(object)

    def __init__(
        self,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        super().__init__()
        self._diagnostics = diagnostics
        self._capture_buffer: AudioCapture | None = None
        self._capture_buffer_lock = Lock()
        self._capture_subscribers: set[Queue[tuple[np.ndarray, float]]] = set()
        self._capture_subscribers_lock = Lock()
        self._audio_queue: Queue[_AudioQueueItem] = Queue(
            maxsize=MAX_QUEUED_CHUNKS
        )
        self._commands: Queue[tuple[str, tuple[object, ...]]] = Queue(
            maxsize=MAX_PENDING_COMMANDS
        )
        self._ui_events: Queue[tuple[str, tuple[object, ...]]] = Queue(maxsize=64)
        self._ui_event_lock = Lock()
        self._pending_ui_events: dict[str, tuple[object, ...]] = {}
        self._level_lock = Lock()
        self._pending_levels: dict[str, float] = {}
        self._wake_event = Event()
        self._shutdown_event = Event()
        self._worker = _AudioWorker(
            self._audio_queue,
            self._commands,
            self._wake_event,
            self._shutdown_event,
            self._post_ui_event,
            self._post_audio_level,
            self._publish_capture_chunk,
            self._diagnostics,
        )

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(30)
        self._poll_timer.timeout.connect(self._dispatch_ui_updates)
        self._poll_timer.start()

        self._thread = Thread(
            target=self._worker.run,
            name="ClassroomAI-Audio",
            daemon=True,
        )
        self._thread.start()

    def refresh_devices(self) -> None:
        self._submit("refresh")

    def _post_ui_event(self, event_name: str, *arguments: object) -> None:
        try:
            self._ui_events.put_nowait((event_name, arguments))
        except Full:
            with self._ui_event_lock:
                self._pending_ui_events[event_name] = arguments

    def _post_audio_level(self, event_name: str, level: float) -> None:
        with self._level_lock:
            self._pending_levels[event_name] = level

    @Slot()
    def _dispatch_ui_updates(self) -> None:
        while True:
            try:
                event_name, arguments = self._ui_events.get_nowait()
            except Empty:
                break
            self._deliver_ui_event(event_name, arguments)

        with self._ui_event_lock:
            pending_events = self._pending_ui_events
            self._pending_ui_events = {}
        for event_name, arguments in pending_events.items():
            self._deliver_ui_event(event_name, arguments)

        with self._level_lock:
            pending_levels = self._pending_levels
            self._pending_levels = {}
        for event_name, level in pending_levels.items():
            getattr(self, event_name).emit(level)

    def _deliver_ui_event(
        self,
        event_name: str,
        arguments: tuple[object, ...],
    ) -> None:
        if event_name == "capture_buffer_changed":
            self._set_capture_buffer(arguments[0])
        else:
            getattr(self, event_name).emit(*arguments)

    def select_input_device(self, device_index: int | None) -> None:
        self._submit("select_input", device_index)

    def select_output_device(self, device_index: int | None) -> None:
        self._submit("select_output", device_index)

    def start_capture(self) -> None:
        self._submit("start_capture")

    def stop_capture(self) -> None:
        self._submit("stop_capture")

    def subscribe_capture_chunks(self) -> Queue[tuple[np.ndarray, float]]:
        """Return a bounded, independent copy stream without opening a new device."""
        subscriber: Queue[tuple[np.ndarray, float]] = Queue(
            maxsize=MAX_CAPTURE_SUBSCRIBER_CHUNKS
        )
        with self._capture_subscribers_lock:
            self._capture_subscribers.add(subscriber)
        return subscriber

    def unsubscribe_capture_chunks(
        self,
        subscriber: Queue[tuple[np.ndarray, float]],
    ) -> None:
        with self._capture_subscribers_lock:
            self._capture_subscribers.discard(subscriber)
        while True:
            try:
                subscriber.get_nowait()
            except Empty:
                return

    def _publish_capture_chunk(self, samples: np.ndarray, captured_at: float) -> None:
        with self._capture_subscribers_lock:
            subscribers = tuple(self._capture_subscribers)
        diagnostics = getattr(self, "_diagnostics", None)
        maximum_depth = 0
        for subscriber in subscribers:
            dropped = False
            try:
                subscriber.put_nowait((samples.copy(), captured_at))
            except Full:
                dropped = True
                try:
                    subscriber.get_nowait()
                except Empty:
                    continue
                try:
                    subscriber.put_nowait((samples.copy(), captured_at))
                except Full:
                    continue
            maximum_depth = max(maximum_depth, subscriber.qsize())
            if diagnostics is not None:
                diagnostics.record_subscriber_queue(
                    subscriber.qsize(),
                    dropped,
                )
        if diagnostics is not None:
            diagnostics.record("subscriber_queue_depth", maximum_depth)

    def play_test_tone(self) -> None:
        self._submit("test_tone")

    def queue_audio(
        self,
        samples: np.ndarray,
        sample_rate: int,
        turn_id: int = -1,
        generation: int = -1,
    ) -> None:
        audio = np.asarray(samples, dtype=np.float32)
        if sample_rate <= 0 or audio.ndim not in (1, 2):
            self.error_occurred.emit(
                "Audio chunks require a positive sample rate and valid shape."
            )
            return
        if audio.shape[0] > sample_rate * MAX_AUDIO_CHUNK_SECONDS:
            self.error_occurred.emit("Audio chunks must not exceed 10 seconds.")
            return
        audio = audio.copy()
        try:
            self._audio_queue.put_nowait(
                _AudioQueueItem(
                    audio=audio,
                    sample_rate=sample_rate,
                    turn_id=turn_id,
                    generation=generation,
                )
            )
        except Full:
            if self._diagnostics is not None:
                self._diagnostics.increment("playback_audio_dropped_chunks")
            self.error_occurred.emit("Audio input queue is full; the chunk was dropped.")
            return
        self._wake_event.set()
        if self._diagnostics is not None:
            self._diagnostics.record(
                "playback_input_queue_depth",
                self._audio_queue.qsize(),
            )

    def end_audio_stream(self, turn_id: int, generation: int) -> None:
        try:
            self._audio_queue.put_nowait(
                _AudioQueueItem(
                    audio=None,
                    sample_rate=0,
                    turn_id=turn_id,
                    generation=generation,
                    end_of_stream=True,
                )
            )
        except Full:
            self.error_occurred.emit(
                "Audio input queue is full; end-of-stream was dropped."
            )
            return
        self._wake_event.set()

    def stop_playback(self) -> None:
        self._submit("stop_playback")

    def _submit(self, command: str, *arguments: object) -> None:
        if not self._thread.is_alive():
            self.error_occurred.emit("Audio worker is not running.")
            return
        try:
            self._commands.put_nowait((command, arguments))
        except Full:
            self.error_occurred.emit(
                "Audio command queue is full; the request was dropped."
            )
            return
        if self._diagnostics is not None:
            self._diagnostics.task_delta("audio_command", 1)
            self._diagnostics.record("queued_audio_commands", self._commands.qsize())
        self._wake_event.set()

    def get_capture_chunk(self, timeout: float = 0.0) -> np.ndarray | None:
        """Read one buffered mono chunk without blocking the audio worker."""
        with self._capture_buffer_lock:
            capture = self._capture_buffer
        return capture.get_chunk(timeout) if capture is not None else None

    def get_timestamped_capture_chunk(
        self,
        timeout: float = 0.0,
    ) -> tuple[np.ndarray, float] | None:
        """Read one captured chunk with its original capture time."""
        with self._capture_buffer_lock:
            capture = self._capture_buffer
        return (
            capture.get_timestamped_chunk(timeout)
            if capture is not None
            else None
        )

    @Slot(object)
    def _set_capture_buffer(self, capture: object) -> None:
        with self._capture_buffer_lock:
            self._capture_buffer = (
                capture if isinstance(capture, AudioCapture) else None
            )

    def shutdown(self) -> None:
        if not self._thread.is_alive():
            return
        self._shutdown_event.set()
        self._wake_event.set()
        self._thread.join(timeout=3.0)
        self._poll_timer.stop()
        if self._thread.is_alive():
            self.error_occurred.emit("Audio worker did not stop cleanly.")
