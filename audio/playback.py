"""Bounded, interruptible audio playback."""

from __future__ import annotations

from math import gcd
from queue import Empty, Full, Queue
from threading import Lock
from collections.abc import Callable

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

MAX_QUEUED_CHUNKS = 40
MAX_AUDIO_CHUNK_SECONDS = 10


class AudioPlayback:
    """Play mono audio chunks through one selected Windows output device."""

    def __init__(
        self,
        device_index: int,
        on_level: Callable[[float], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.device_index = device_index
        self._on_level = on_level
        self._on_finished = on_finished
        self._on_error = on_error
        self._stream: sd.OutputStream | None = None
        self._channels = 0
        self.sample_rate = 0
        self._chunks: Queue[np.ndarray] = Queue(maxsize=MAX_QUEUED_CHUNKS)
        self._state_lock = Lock()
        self._is_playing = False
        self._current_chunk: np.ndarray | None = None
        self._current_offset = 0
        self._stream_ended = False

    @property
    def is_playing(self) -> bool:
        with self._state_lock:
            return self._is_playing

    @property
    def is_running(self) -> bool:
        return self._stream is not None and self._stream.active

    def start(self) -> None:
        """Open the output device and start its callback-driven stream."""
        device = sd.query_devices(self.device_index)
        max_channels = int(device["max_output_channels"])
        if max_channels < 1:
            raise sd.PortAudioError(f"Device {self.device_index} has no output channels.")

        self._channels = min(max_channels, 2)
        self.sample_rate = int(round(float(device["default_samplerate"])))
        sd.check_output_settings(
            device=self.device_index,
            channels=self._channels,
            dtype="float32",
            samplerate=self.sample_rate,
        )
        stream = sd.OutputStream(
            device=self.device_index,
            samplerate=self.sample_rate,
            channels=self._channels,
            dtype="float32",
            blocksize=1_024,
            callback=self._audio_callback,
        )
        try:
            stream.start()
        except sd.PortAudioError:
            stream.close()
            raise
        self._stream = stream
        with self._state_lock:
            self._stream_ended = False

    def queue_audio(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Queue a mono chunk, resampling it to the output device rate."""
        if self._stream is None or sample_rate <= 0:
            raise ValueError("Playback must be started and sample_rate must be positive.")

        chunk = np.asarray(samples, dtype=np.float32)
        if chunk.ndim == 2:
            chunk = np.mean(chunk, axis=1, dtype=np.float32)
        elif chunk.ndim != 1:
            raise ValueError("Audio chunks must be mono or have shape (frames, channels).")
        if chunk.size == 0:
            return True
        if chunk.size > sample_rate * MAX_AUDIO_CHUNK_SECONDS:
            raise ValueError("Audio chunks must not exceed 10 seconds.")

        chunk = np.nan_to_num(chunk, copy=True, nan=0.0, posinf=1.0, neginf=-1.0)
        if sample_rate != self.sample_rate:
            divisor = gcd(sample_rate, self.sample_rate)
            chunk = resample_poly(
                chunk,
                self.sample_rate // divisor,
                sample_rate // divisor,
            ).astype(np.float32, copy=False)

        chunk = np.clip(chunk, -1.0, 1.0)
        queue_full = False
        with self._state_lock:
            if self._stream_ended:
                raise ValueError("Audio stream has already ended.")
            try:
                self._chunks.put_nowait(chunk)
            except Full:
                queue_full = True
            if not queue_full and not self._is_playing:
                self._is_playing = True
        if queue_full:
            if self._on_error is not None:
                self._on_error("Playback queue is full; the audio chunk was dropped.")
            return False
        return True

    def end_audio_stream(self) -> None:
        """Mark the producer complete without blocking the audio callback."""
        notify_finished = False
        with self._state_lock:
            self._stream_ended = True
            if (
                self._is_playing
                and self._current_chunk is None
                and self._chunks.empty()
            ):
                self._is_playing = False
                notify_finished = True
        if notify_finished and self._on_finished is not None:
            self._on_finished()

    def stop(self, notify_finished: bool = True) -> None:
        """Abort playback immediately, close the stream, and clear queued audio."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.abort()
            finally:
                stream.close()

        while True:
            try:
                self._chunks.get_nowait()
            except Empty:
                break

        with self._state_lock:
            self._current_chunk = None
            self._current_offset = 0
            was_playing = self._is_playing
            self._is_playing = False
            self._stream_ended = False
        if was_playing and notify_finished and self._on_finished is not None:
            self._on_finished()

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        timing: object,
        status: sd.CallbackFlags,
    ) -> None:
        del timing, status
        outdata.fill(0)
        written = 0
        notify_finished = False
        with self._state_lock:
            while written < frames:
                if (
                    self._current_chunk is None
                    or self._current_offset >= self._current_chunk.size
                ):
                    try:
                        self._current_chunk = self._chunks.get_nowait()
                        self._current_offset = 0
                    except Empty:
                        break

                remaining = self._current_chunk.size - self._current_offset
                count = min(frames - written, remaining)
                start = self._current_offset
                end = start + count
                outdata[written : written + count, :] = (
                    self._current_chunk[start:end, None]
                )
                self._current_offset = end
                written += count

            if (
                self._current_chunk is not None
                and self._current_offset >= self._current_chunk.size
            ):
                self._current_chunk = None
                self._current_offset = 0

            if (
                self._stream_ended
                and self._current_chunk is None
                and self._chunks.empty()
                and self._is_playing
            ):
                self._is_playing = False
                notify_finished = True

        rms = float(np.sqrt(np.mean(np.square(outdata))))
        if self._on_level is not None:
            self._on_level(rms)

        if notify_finished and self._on_finished is not None:
            self._on_finished()
