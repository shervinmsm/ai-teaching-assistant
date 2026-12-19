"""Local, streaming wake-word detection using the shared audio capture stream."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path, PurePosixPath
from queue import Empty
import re
import shutil
import stat
import tempfile
from threading import Event, Lock, Thread
from time import monotonic
from typing import Callable, Protocol
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from PySide6.QtCore import QObject, Signal

from config import WAKE_WORD_COOLDOWN_SECONDS

WAKE_WORD_PHRASE = "gemini speak"
WAKE_WORD_TOKENS = tuple(WAKE_WORD_PHRASE.split())
WAKE_WORD_GRAMMAR = '["gemini speak", "[unk]"]'
PARTIAL_PHRASE_STABILITY_SECONDS = 0.3
VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
MAX_MODEL_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_MODEL_CONTENT_BYTES = 250 * 1024 * 1024
DOWNLOAD_CHUNK_BYTES = 64 * 1024
CAPTURE_QUEUE_TIMEOUT_SECONDS = 0.1


class CaptureChunkQueue(Protocol):
    def get(
        self,
        block: bool = True,
        timeout: float | None = None,
    ) -> tuple[np.ndarray, float]:
        ...

    def get_nowait(self) -> tuple[np.ndarray, float]:
        ...


class WakeWordError(RuntimeError):
    """Raised when the local wake-word model cannot be prepared or loaded."""


class VoskRecognizer(Protocol):
    def AcceptWaveform(self, data: bytes) -> bool:
        ...

    def Result(self) -> str:
        ...

    def PartialResult(self) -> str:
        ...


class WakeWordDetector(Protocol):
    def process_chunk(self, samples: np.ndarray) -> bool:
        ...


def _model_cache_directory() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ClassroomAI" / "wake_word"
    return Path.home() / ".classroomai" / "wake_word"


def _is_valid_model_directory(path: Path) -> bool:
    return all((path / required).is_dir() for required in ("am", "conf", "graph"))


def _safe_extract_model(archive_path: Path, extraction_root: Path) -> Path:
    total_content_bytes = 0
    expected_root = PurePosixPath(VOSK_MODEL_NAME)
    extraction_root.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = archive.infolist()
            for member in members:
                relative_path = PurePosixPath(member.filename)
                if (
                    relative_path.is_absolute()
                    or "\\" in member.filename
                    or any(part in ("", ".", "..") for part in relative_path.parts)
                    or not relative_path.parts
                    or relative_path.parts[0] != VOSK_MODEL_NAME
                ):
                    raise WakeWordError("The downloaded wake-word model archive has an unsafe path.")

                unix_mode = member.external_attr >> 16
                if stat.S_ISLNK(unix_mode):
                    raise WakeWordError("The downloaded wake-word model archive contains a symbolic link.")

                total_content_bytes += member.file_size
                if total_content_bytes > MAX_MODEL_CONTENT_BYTES:
                    raise WakeWordError("The downloaded wake-word model archive is unexpectedly large.")

                destination = extraction_root.joinpath(*relative_path.parts)
                if not destination.resolve().is_relative_to(extraction_root.resolve()):
                    raise WakeWordError("The downloaded wake-word model archive has an unsafe path.")
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue

                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target)
    except zipfile.BadZipFile as error:
        raise WakeWordError("The downloaded wake-word model is not a valid ZIP archive.") from error

    model_path = extraction_root.joinpath(*expected_root.parts)
    if not _is_valid_model_directory(model_path):
        raise WakeWordError("The downloaded wake-word model archive is missing required model files.")
    return model_path


def _download_model_archive(archive_path: Path, status_callback: Callable[[str], None]) -> None:
    status_callback("Downloading the local English wake-word model (about 40 MB)...")
    request = Request(VOSK_MODEL_URL, headers={"User-Agent": "ClassroomAI"})
    total_bytes = 0
    try:
        with urlopen(request, timeout=30) as response, archive_path.open("wb") as archive:
            content_length = response.headers.get("Content-Length")
            if content_length is not None and int(content_length) > MAX_MODEL_ARCHIVE_BYTES:
                raise WakeWordError("The wake-word model download is larger than expected.")
            while True:
                chunk = response.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_MODEL_ARCHIVE_BYTES:
                    raise WakeWordError("The wake-word model download is larger than expected.")
                archive.write(chunk)
    except WakeWordError:
        raise
    except (OSError, ValueError) as error:
        raise WakeWordError(f"Could not download the local wake-word model: {error}") from error


def _load_vosk_model(status_callback: Callable[[str], None]) -> object:
    try:
        from vosk import Model
    except ImportError as error:
        raise WakeWordError(
            "Vosk is not installed. Install the project dependencies to enable local wake-word detection."
        ) from error

    cache_directory = _model_cache_directory()
    model_path = cache_directory / VOSK_MODEL_NAME
    if not _is_valid_model_directory(model_path):
        if model_path.exists():
            raise WakeWordError(
                f"The cached wake-word model at {model_path} is incomplete. "
                "Remove that model folder and enable wake-word detection again."
            )
        cache_directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="vosk-download-", dir=cache_directory) as temporary:
            temporary_directory = Path(temporary)
            archive_path = temporary_directory / "model.zip"
            _download_model_archive(archive_path, status_callback)
            extracted_path = _safe_extract_model(
                archive_path,
                temporary_directory / "extracted",
            )
            os.replace(extracted_path, model_path)

    status_callback("Loading the local English wake-word model...")
    try:
        return Model(str(model_path))
    except Exception as error:
        raise WakeWordError(f"Could not load the local wake-word model: {error}") from error


def _normalise_phrase(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z]+", text.casefold()))


class LocalWakeWordDetector:
    """Convert audio chunks into exact wake-phrase decisions using a Vosk recognizer."""

    def __init__(
        self,
        recognizer: VoskRecognizer,
        cooldown_seconds: float = WAKE_WORD_COOLDOWN_SECONDS,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if cooldown_seconds < 0:
            raise ValueError("Wake-word cooldown cannot be negative.")
        self._recognizer = recognizer
        self._cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._last_activation = -math.inf
        self._partial_candidate_since: float | None = None

    @classmethod
    def from_model(
        cls,
        model: object,
        sample_rate: int,
        cooldown_seconds: float = WAKE_WORD_COOLDOWN_SECONDS,
        clock: Callable[[], float] = monotonic,
    ) -> LocalWakeWordDetector:
        try:
            from vosk import KaldiRecognizer
        except ImportError as error:
            raise WakeWordError("Vosk is not installed.") from error

        recognizer = KaldiRecognizer(model, sample_rate, WAKE_WORD_GRAMMAR)
        return cls(recognizer, cooldown_seconds, clock)

    def process_chunk(self, samples: np.ndarray) -> bool:
        audio = np.nan_to_num(samples, copy=False)
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2", copy=False).tobytes()
        now = self._clock()
        if self._recognizer.AcceptWaveform(pcm):
            self._partial_candidate_since = None
            result = json.loads(self._recognizer.Result())
            transcript = result.get("text", "")
            return self._activate_if_exact_phrase(transcript, now)

        result = json.loads(self._recognizer.PartialResult())
        transcript = result.get("partial", "")
        if not self._is_exact_phrase(transcript):
            self._partial_candidate_since = None
            return False
        if self._partial_candidate_since is None:
            self._partial_candidate_since = now
            return False
        if now - self._partial_candidate_since < PARTIAL_PHRASE_STABILITY_SECONDS:
            return False
        self._partial_candidate_since = None
        return self._activate_if_exact_phrase(transcript, now)

    @staticmethod
    def _is_exact_phrase(transcript: object) -> bool:
        return (
            isinstance(transcript, str)
            and _normalise_phrase(transcript) == WAKE_WORD_TOKENS
        )

    def _activate_if_exact_phrase(self, transcript: object, now: float) -> bool:
        if not self._is_exact_phrase(transcript):
            return False
        if now - self._last_activation < self._cooldown_seconds:
            return False
        self._last_activation = now
        return True


class WakeWordService(QObject):
    """Run local wake-word detection on a subscribed copy of shared microphone audio."""

    status_changed = Signal(str)
    wake_word_detected = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        cooldown_seconds: float = WAKE_WORD_COOLDOWN_SECONDS,
        model_loader: Callable[[Callable[[str], None]], object] = _load_vosk_model,
        detector_factory: Callable[[object, int, float], WakeWordDetector] | None = None,
    ) -> None:
        super().__init__()
        self._cooldown_seconds = cooldown_seconds
        self._model_loader = model_loader
        self._detector_factory = detector_factory or self._create_detector
        self._lock = Lock()
        self._wake_event = Event()
        self._shutdown_event = Event()
        self._enabled = False
        self._capture_active = False
        self._sample_rate = 0
        self._capture_epoch = 0
        self._audio_queue: CaptureChunkQueue | None = None
        self._thread = Thread(target=self._run, name="WakeWordService", daemon=True)
        self._thread.start()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def enable(self, audio_queue: CaptureChunkQueue) -> None:
        with self._lock:
            if self._enabled:
                return
            self._audio_queue = audio_queue
            self._enabled = True
            self._capture_epoch += 1
        self.status_changed.emit("Preparing local wake-word detection...")
        self._wake_event.set()

    def disable(self) -> None:
        with self._lock:
            self._enabled = False
            self._audio_queue = None
            self._capture_epoch += 1
        self._wake_event.set()
        self.status_changed.emit("Wake-word detection stopped.")

    def set_capture_state(self, active: bool, sample_rate: int = 0) -> None:
        with self._lock:
            if self._capture_active != active or self._sample_rate != sample_rate:
                self._capture_epoch += 1
            self._capture_active = active
            self._sample_rate = sample_rate if active else 0
            audio_queue = self._audio_queue
        if not active and audio_queue is not None:
            while True:
                try:
                    audio_queue.get_nowait()
                except Empty:
                    break
        self._wake_event.set()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        self._wake_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)

    def _create_detector(
        self,
        model: object,
        sample_rate: int,
        cooldown_seconds: float,
    ) -> WakeWordDetector:
        return LocalWakeWordDetector.from_model(model, sample_rate, cooldown_seconds)

    def _set_status(self, status: str) -> None:
        self.status_changed.emit(status)

    def _run(self) -> None:
        model: object | None = None
        detector: WakeWordDetector | None = None
        current_epoch = -1
        reported_status = ""

        while not self._shutdown_event.is_set():
            with self._lock:
                enabled = self._enabled
                capture_active = self._capture_active
                sample_rate = self._sample_rate
                capture_epoch = self._capture_epoch
                audio_queue = self._audio_queue

            if not enabled:
                model = None
                detector = None
                current_epoch = -1
                reported_status = ""
                self._wake_event.wait(0.25)
                self._wake_event.clear()
                continue

            try:
                if model is None:
                    model = self._model_loader(self._set_status)
                if not capture_active or sample_rate <= 0 or audio_queue is None:
                    if reported_status != "Waiting for the selected microphone...":
                        reported_status = "Waiting for the selected microphone..."
                        self._set_status(reported_status)
                    self._wake_event.wait(0.25)
                    self._wake_event.clear()
                    continue

                if detector is None or current_epoch != capture_epoch:
                    detector = self._detector_factory(
                        model,
                        sample_rate,
                        self._cooldown_seconds,
                    )
                    current_epoch = capture_epoch
                    reported_status = "Listening locally for “Gemini, speak.”"
                    self._set_status(reported_status)

                try:
                    samples, _ = audio_queue.get(
                        timeout=CAPTURE_QUEUE_TIMEOUT_SECONDS
                    )
                except Empty:
                    continue

                if detector.process_chunk(samples):
                    with self._lock:
                        still_enabled = self._enabled and self._capture_active
                    if still_enabled:
                        self.wake_word_detected.emit()
            except Exception as error:
                message = f"Wake-word detection failed: {error}"
                with self._lock:
                    was_enabled = self._enabled
                    self._enabled = False
                    self._audio_queue = None
                    self._capture_epoch += 1
                if was_enabled:
                    self._set_status(message)
                    self.error_occurred.emit(message)
                model = None
                detector = None

        model = None
        detector = None
