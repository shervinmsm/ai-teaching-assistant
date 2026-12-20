"""Low-overhead, content-free performance diagnostics."""

from __future__ import annotations

from collections import defaultdict, deque
import ctypes
from ctypes import wintypes
import importlib
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import threading
from time import monotonic, time
from typing import Any


_SAMPLE_LIMIT = 120
_LONG_OPERATION_MS = 50.0
_SUMMARY_INTERVAL_SECONDS = 10.0


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]


class PerformanceDiagnostics:
    """Collect aggregate timings and resource samples without storing content."""

    def __init__(
        self,
        log_path: str | Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.log_path = Path(log_path) if log_path else (
            Path(__file__).resolve().parents[1] / "data" / "performance.log"
        )
        self._lock = threading.Lock()
        self._enabled = enabled
        self._stopped = threading.Event()
        self._values: dict[str, float] = {}
        self._samples: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=_SAMPLE_LIMIT)
        )
        self._counters: dict[str, int] = defaultdict(int)
        self._task_counts: dict[str, int] = defaultdict(int)
        self._assistant_failure: dict[str, Any] | None = None
        self._memory_baseline_mb: float | None = None
        self._last_process_sample: tuple[float, float] | None = None
        self._logger = logging.getLogger(
            f"classroomai.performance.{id(self)}"
        )
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler: RotatingFileHandler | None = None
        self._thread = threading.Thread(
            target=self._monitor,
            name="ClassroomAI-Performance",
            daemon=True,
        )
        self._thread.start()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._stopped.is_set():
                return
            self._enabled = bool(enabled)
            if not self._enabled:
                self._values.clear()
                self._samples.clear()
                self._counters.clear()
                self._task_counts.clear()
                self._assistant_failure = None
    def record(self, name: str, value: float) -> None:
        with self._lock:
            if not self._enabled:
                return
            numeric_value = float(value)
            self._values[name] = numeric_value
            self._samples[name].append(numeric_value)

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            if self._enabled:
                self._counters[name] += amount

    def task_delta(self, category: str, delta: int) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._task_counts[category] = max(
                0,
                self._task_counts[category] + delta,
            )
            self._counters["queued_tasks"] = sum(self._task_counts.values())
            if category == "document_search":
                self._counters["pending_document_searches"] = (
                    self._task_counts[category]
                )

    def record_capture_callback(
        self,
        duration_ms: float,
        status: object,
        queue_depth: int,
        dropped_chunks: int,
        captured_at: float,
    ) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._record_locked("audio_callback_ms", duration_ms)
            self._values["capture_queue_depth"] = float(queue_depth)
            self._values["audio_dropped_chunks"] = float(dropped_chunks)
            self._values["last_capture_timestamp"] = captured_at
            if status:
                self._counters["portaudio_callback_status_events"] += 1
                if isinstance(status, int):
                    self._values["portaudio_callback_status_flags"] = float(status)
            if _has_input_overflow(status):
                self._counters["portaudio_input_overruns"] += 1

    def record_subscriber_queue(self, queue_depth: int, dropped: bool) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._values["subscriber_queue_depth"] = float(queue_depth)
            if dropped:
                self._counters["subscriber_dropped_chunks"] += 1

    def record_transcription_batch(
        self,
        capture_to_submit_ms: float,
        send_duration_ms: float,
        pending_batches: int,
        captured_at: float,
    ) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._record_locked("capture_to_submission_ms", capture_to_submit_ms)
            self._record_locked("gemini_send_ms", send_duration_ms)
            self._values["pending_transcription_batches"] = float(pending_batches)
            self._values["last_submitted_capture_timestamp"] = captured_at
            self._values["audio_backlog_age_ms"] = max(
                0.0,
                (time() - captured_at) * 1_000,
            )

    def record_transcription_complete(
        self,
        captured_at: float,
        completed_at: float,
    ) -> None:
        self.record(
            "transcription_latency_ms",
            max(0.0, (completed_at - captured_at) * 1_000),
        )

    def record_gemini_request(
        self,
        duration_ms: float,
        operation: str = "assistant",
    ) -> None:
        self.record("gemini_request_ms", duration_ms)
        self.record(f"gemini_{operation}_request_ms", duration_ms)

    def record_assistant_stream(
        self,
        *,
        first_chunk_ms: float | None,
        chunk_count: int,
        character_count: int,
    ) -> None:
        if first_chunk_ms is not None:
            self.record(
                "gemini_assistant_first_chunk_ms",
                first_chunk_ms,
            )
        self.record("gemini_assistant_chunk_count", float(chunk_count))
        self.record(
            "gemini_assistant_response_characters",
            float(character_count),
        )

    def record_assistant_sentence(self, *, first_sentence_ms: float) -> None:
        self.record(
            "gemini_assistant_first_sentence_ms",
            first_sentence_ms,
        )

    def record_assistant_answer_complete(self, duration_ms: float) -> None:
        self.record(
            "gemini_assistant_answer_complete_ms",
            duration_ms,
        )

    def record_tts_first_request(self, duration_ms: float) -> None:
        self.record(
            "gemini_tts_first_request_ms",
            duration_ms,
        )

    def record_tts_first_audio(self, duration_ms: float) -> None:
        self.record(
            "gemini_tts_first_audio_ms",
            duration_ms,
        )

    def record_tts_first_playback(self, duration_ms: float) -> None:
        self.record(
            "gemini_tts_first_playback_ms",
            duration_ms,
        )

    def record_assistant_failure(
        self,
        error: Exception,
        *,
        duration_ms: float,
        request_id: int | None,
        sensitive_values: tuple[str, ...] = (),
    ) -> None:
        with self._lock:
            if not self._enabled:
                return
            category = _assistant_failure_category(error)
            self._record_locked(
                "gemini_assistant_failure_duration_ms",
                duration_ms,
            )
            self._counters[
                f"gemini_assistant_failure_{category}"
            ] += 1
            self._assistant_failure = _assistant_failure_details(
                error,
                duration_ms=duration_ms,
                request_id=request_id,
                category=category,
                sensitive_values=sensitive_values,
            )

    def record_assistant_context(
        self,
        *,
        estimated_input_tokens_before: int,
        estimated_input_tokens: int,
        history_characters: int,
        pdf_context_characters: int,
        prompt_characters: int,
        retrieved_passage_count: int,
        retained_passage_count: int,
        passage_character_limit: int,
    ) -> None:
        self.record(
            "gemini_assistant_estimated_input_tokens_before",
            float(estimated_input_tokens_before),
        )
        self.record(
            "gemini_assistant_estimated_input_tokens",
            float(estimated_input_tokens),
        )
        self.record(
            "gemini_assistant_history_characters",
            float(history_characters),
        )
        self.record(
            "gemini_assistant_pdf_characters",
            float(pdf_context_characters),
        )
        self.record(
            "gemini_assistant_prompt_characters",
            float(prompt_characters),
        )
        self.record(
            "gemini_assistant_passage_character_limit",
            float(passage_character_limit),
        )
        self.record(
            "gemini_assistant_retrieved_passages",
            float(retrieved_passage_count),
        )
        self.record(
            "gemini_assistant_retained_passages",
            float(retained_passage_count),
        )

    def record_document_search(self, duration_ms: float) -> None:
        self.record("document_search_ms", duration_ms)

    def record_ui_update(self, name: str, duration_ms: float) -> None:
        self.record(name, duration_ms)
        self.increment("ui_updates")
        if duration_ms >= _LONG_OPERATION_MS:
            self.increment("long_gui_operations")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if not self._enabled:
                return {"enabled": False}
            values = dict(self._values)
            counters = dict(self._counters)
            averages = {
                name: sum(samples) / len(samples)
                for name, samples in self._samples.items()
                if samples
            }
        return {
            "enabled": True,
            "values": values,
            "averages": averages,
            "counters": counters,
            "assistant_failure": self._assistant_failure,
        }

    def close(self) -> None:
        with self._lock:
            self._enabled = False
        self._stopped.set()
        self._thread.join(timeout=2.0)
        self._close_logger()

    def _record_locked(self, name: str, value: float) -> None:
        numeric_value = float(value)
        self._values[name] = numeric_value
        self._samples[name].append(numeric_value)

    def _monitor(self) -> None:
        last_summary = monotonic()
        while not self._stopped.wait(1.0):
            if not self.enabled:
                self._close_logger()
                continue
            self._ensure_logger()
            self._sample_process()
            now = monotonic()
            if now - last_summary >= _SUMMARY_INTERVAL_SECONDS:
                self._write_summary()
                last_summary = now

    def _sample_process(self) -> None:
        memory_mb = _working_set_mb()
        cpu_seconds = _process_cpu_seconds()
        now = monotonic()
        self.record("memory_mb", memory_mb)
        with self._lock:
            if not self._enabled:
                return
            if self._memory_baseline_mb is None:
                self._memory_baseline_mb = memory_mb
            self._values["memory_growth_mb"] = (
                memory_mb - self._memory_baseline_mb
            )
            previous = self._last_process_sample
            self._last_process_sample = (now, cpu_seconds)
            if previous is not None:
                elapsed = now - previous[0]
                cpu_elapsed = max(0.0, cpu_seconds - previous[1])
                cpu_percent = (
                    cpu_elapsed / elapsed / max(1, os.cpu_count() or 1) * 100
                    if elapsed > 0
                    else 0.0
                )
                self._record_locked("cpu_percent", cpu_percent)
            self._values["active_worker_threads"] = float(
                max(
                    0,
                    sum(
                        thread.name.startswith("ClassroomAI-")
                        for thread in threading.enumerate()
                    )
                    - 1,
                )
            )

    def _ensure_logger(self) -> None:
        with self._lock:
            if self._handler is not None:
                return
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                self.log_path,
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
            self._logger.addHandler(handler)
            self._handler = handler

    def _write_summary(self) -> None:
        snapshot = self.snapshot()
        if snapshot.get("enabled"):
            self._logger.info(
                "%s",
                json.dumps(snapshot, separators=(",", ":"), sort_keys=True),
            )

    def _close_logger(self) -> None:
        with self._lock:
            handler = self._handler
            self._handler = None
            if handler is not None:
                self._logger.removeHandler(handler)
        if handler is not None:
            handler.close()


def _has_input_overflow(status: object) -> bool:
    return bool(getattr(status, "input_overflow", False))


def _assistant_failure_category(error: Exception) -> str:
    for current in _exception_chain(error):
        name = type(current).__name__.casefold()
        message = str(current).casefold()
        searchable = f"{name} {message}"
        if (
            "readtimeout" in searchable
            or "read timeout" in searchable
            or ("read" in searchable and "timeout" in searchable)
        ):
            return "read_timeout"
        if "timeout" in searchable:
            return "timeout"
        if any(
            token in searchable
            for token in ("connection", "network", "dns", "proxy")
        ):
            return "connection"
        if "apierror" in searchable or "status_code" in searchable:
            return "api"
    return "unknown"


def _assistant_failure_details(
    error: Exception,
    *,
    duration_ms: float,
    request_id: int | None,
    category: str,
    sensitive_values: tuple[str, ...],
) -> dict[str, Any]:
    chain = []
    for current in _exception_chain(error):
        chain.append(
            {
                "type": (
                    f"{type(current).__module__}.{type(current).__name__}"
                ),
                "message": _sanitize_diagnostic_text(
                    str(current),
                    sensitive_values,
                ),
            }
        )
    original = chain[-1] if chain else {}
    return {
        "duration_ms": duration_ms,
        "request_id": request_id,
        "category": category,
        "original_exception_type": original.get("type"),
        "original_exception_message": original.get("message"),
        "cause_chain": chain,
    }


def _exception_chain(error: Exception) -> tuple[Exception, ...]:
    chain: list[Exception] = []
    seen: set[int] = set()
    current: Exception | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return tuple(chain)


def _sanitize_diagnostic_text(
    text: str,
    sensitive_values: tuple[str, ...],
) -> str:
    sanitized = text
    secret_values = [
        os.environ.get("GEMINI_API_KEY", ""),
        os.environ.get("GOOGLE_API_KEY", ""),
        os.environ.get("GOOGLE_GENAI_API_KEY", ""),
    ]
    secret_values.extend(sensitive_values)
    for secret in secret_values:
        if secret:
            sanitized = sanitized.replace(secret, "[redacted]")
    sanitized = re.sub(
        r"(?i)([\"']?authorization[\"']?\s*[:=]\s*)"
        r"(?:bearer\s+)?[^,\s;}\"']+",
        r"\1[redacted]",
        sanitized,
    )
    sanitized = re.sub(
        r"(?i)([\"']?(?:x-goog-api-key|api[_-]?key)[\"']?\s*[:=]\s*)"
        r"[^,\s;&}\"']+",
        r"\1[redacted]",
        sanitized,
    )
    return sanitized


def _working_set_mb() -> float:
    if os.name == "nt":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        process = kernel32.GetCurrentProcess()
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        success = psapi.GetProcessMemoryInfo(
            process,
            ctypes.byref(counters),
            counters.cb,
        )
        if success:
            return counters.WorkingSetSize / (1024 * 1024)
    try:
        resource_module = importlib.import_module("resource")
        resident = resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss
        return resident / (1024 if os.name != "darwin" else 1024 * 1024)
    except (ImportError, OSError, ValueError):
        return 0.0


def _process_cpu_seconds() -> float:
    if os.name == "nt":
        creation = _FileTime()
        exit_time = _FileTime()
        kernel = _FileTime()
        user = _FileTime()
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.GetProcessTimes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
            ctypes.POINTER(_FileTime),
        ]
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        if kernel32.GetProcessTimes(
            process,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            return (_filetime_value(kernel) + _filetime_value(user)) / 10_000_000
    try:
        resource_module = importlib.import_module("resource")
        usage = resource_module.getrusage(resource_module.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime
    except (ImportError, OSError, ValueError):
        return 0.0


def _filetime_value(value: _FileTime) -> int:
    return (value.high << 32) | value.low
