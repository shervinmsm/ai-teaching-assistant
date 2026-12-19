"""Non-persistent, bounded-chunk audio capture."""

from __future__ import annotations

from queue import Empty, Full, Queue
from collections.abc import Callable
from time import perf_counter, time

import numpy as np
import sounddevice as sd

from diagnostics.performance import PerformanceDiagnostics

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHUNK_FRAMES = 1_024
MAX_QUEUED_CHUNKS = 256


class AudioCapture:
    """Capture mono float audio and retain only a small rolling chunk queue."""

    def __init__(
        self,
        device_index: int,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_frames: int = DEFAULT_CHUNK_FRAMES,
        on_level: Callable[[float], None] | None = None,
        on_chunk: Callable[[np.ndarray, float], None] | None = None,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.chunk_frames = chunk_frames
        self._on_level = on_level
        self._on_chunk = on_chunk
        self._diagnostics = diagnostics
        self._dropped_chunks = 0
        self._stream: sd.InputStream | None = None
        self._chunks: Queue[tuple[np.ndarray, float]] = Queue(
            maxsize=MAX_QUEUED_CHUNKS
        )

    @property
    def is_running(self) -> bool:
        return self._stream is not None and self._stream.active

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    def start(self) -> int:
        """Start capture, falling back to the device default rate if required."""
        device = sd.query_devices(self.device_index)
        if int(device["max_input_channels"]) < 1:
            raise sd.PortAudioError(f"Device {self.device_index} has no input channels.")

        try:
            sd.check_input_settings(
                device=self.device_index,
                channels=1,
                dtype="float32",
                samplerate=self.sample_rate,
            )
        except sd.PortAudioError:
            fallback_rate = int(round(float(device["default_samplerate"])))
            if fallback_rate == self.sample_rate:
                raise
            sd.check_input_settings(
                device=self.device_index,
                channels=1,
                dtype="float32",
                samplerate=fallback_rate,
            )
            self.sample_rate = fallback_rate

        stream = sd.InputStream(
            device=self.device_index,
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_frames,
            callback=self._audio_callback,
        )
        try:
            stream.start()
        except sd.PortAudioError:
            stream.close()
            raise

        self._stream = stream
        return self.sample_rate

    def get_chunk(self, timeout: float = 0.0) -> np.ndarray | None:
        """Return the next mono chunk, or None when no chunk is available."""
        captured_chunk = self.get_timestamped_chunk(timeout)
        return captured_chunk[0] if captured_chunk is not None else None

    def get_timestamped_chunk(
        self,
        timeout: float = 0.0,
    ) -> tuple[np.ndarray, float] | None:
        """Return a mono chunk and its capture time as a Unix timestamp."""
        try:
            if timeout <= 0:
                return self._chunks.get_nowait()
            return self._chunks.get(timeout=timeout)
        except Empty:
            return None

    def stop(self) -> None:
        """Stop capture and discard queued audio from the old stream."""
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                if stream.active:
                    stream.stop()
            finally:
                stream.close()
        self._discard_queued_chunks()

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        timing: object,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, timing
        callback_started = perf_counter()
        chunk = indata[:, 0].copy()
        captured_at = time()
        try:
            self._chunks.put_nowait((chunk, captured_at))
        except Full:
            self._dropped_chunks += 1
            try:
                self._chunks.get_nowait()
            except Empty:
                pass
            self._chunks.put_nowait((chunk, captured_at))

        if self._on_chunk is not None:
            self._on_chunk(chunk, captured_at)

        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if self._on_level is not None:
            self._on_level(rms)
        if self._diagnostics is not None:
            self._diagnostics.record_capture_callback(
                (perf_counter() - callback_started) * 1_000,
                status,
                self._chunks.qsize(),
                self._dropped_chunks,
                captured_at,
            )

    def _discard_queued_chunks(self) -> None:
        while True:
            try:
                self._chunks.get_nowait()
            except Empty:
                return
