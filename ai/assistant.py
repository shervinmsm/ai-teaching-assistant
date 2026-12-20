"""Background assistant orchestration for local context and Gemini answers."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import re
from threading import Event, Lock
from time import monotonic
from typing import Callable, Iterable, Protocol

from PySide6.QtCore import QObject, Signal

from ai.context import (
    AssistantReference,
    ConversationMessage,
    build_assistant_context,
)
from ai.gemini import GeminiAssistant, GeminiAssistantError
from audio.transcription import TranscriptSegment
from config import (
    ASSISTANT_MAX_CONVERSATION_TURNS,
    ASSISTANT_MAX_HISTORY_CHARACTERS,
    ASSISTANT_MAX_PASSAGE_CHARACTERS,
    ASSISTANT_MAX_PDF_PASSAGES,
    ASSISTANT_MAX_QUESTION_CHARACTERS,
    ASSISTANT_MAX_TRANSCRIPT_CHARACTERS,
    ASSISTANT_MAX_TRANSCRIPT_SEGMENTS,
    ASSISTANT_MAX_RECENT_HISTORY_MESSAGES,
    DEFAULT_LANGUAGE,
    DEFAULT_RESPONSE_STYLE,
)
from diagnostics.performance import PerformanceDiagnostics
from knowledge.search import SearchMatch

SOURCE_MARKER_PATTERN = re.compile(r"\[S(\d+)\]")
MAX_CONCURRENT_ASSISTANT_REQUESTS = 2
COMMON_SENTENCE_ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "mx", "dr", "prof", "sr", "jr", "st", "no",
        "no.", "vs", "etc", "eg", "e.g", "ie", "i.e", "fig", "dept",
    }
)


class SentenceAccumulator:
    """Split streamed text into complete sentences across arbitrary chunks."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, text: str) -> tuple[str, ...]:
        if not text:
            return ()
        self._buffer += text
        return self._extract_complete()

    def flush(self) -> tuple[str, ...]:
        text = self._buffer.strip()
        self._buffer = ""
        return (text,) if text else ()

    def _extract_complete(self) -> tuple[str, ...]:
        sentences: list[str] = []
        search_from = 0
        while search_from < len(self._buffer):
            boundary = self._find_next_boundary(search_from)
            if boundary is None:
                break
            end = boundary + 1
            while end < len(self._buffer) and self._buffer[end] in "\")]}\"'":
                end += 1
            sentence = self._buffer[:end].strip()
            if sentence:
                sentences.append(sentence)
            self._buffer = self._buffer[end:].lstrip()
            search_from = 0
        return tuple(sentences)

    def _find_next_boundary(self, start: int) -> int | None:
        for index in range(start, len(self._buffer)):
            punctuation = self._buffer[index]
            if punctuation not in ".?!":
                continue
            if punctuation == "." and not self._is_period_boundary(index):
                continue
            next_index = index + 1
            while (
                next_index < len(self._buffer)
                and self._buffer[next_index] in "\")]}\"'"
            ):
                next_index += 1
            if next_index >= len(self._buffer):
                return index
            if self._buffer[next_index].isspace():
                return index
            if punctuation != "." and self._buffer[next_index].isalpha():
                return index
        return None

    def _is_period_boundary(self, index: int) -> bool:
        previous = index - 1
        next_index = index + 1
        if previous >= 0 and next_index < len(self._buffer):
            if self._buffer[previous].isdigit() and self._buffer[next_index].isdigit():
                return False
        word_start = previous
        while word_start >= 0 and self._buffer[word_start].isalpha():
            word_start -= 1
        word = self._buffer[word_start + 1:index].casefold()
        if word in COMMON_SENTENCE_ABBREVIATIONS:
            return False
        if len(word) == 1:
            return False
        return True


@dataclass(frozen=True)
class AssistantReply:
    question: str
    answer: str
    references: tuple[AssistantReference, ...]
    request_id: int | None = None
    generation: int | None = None


class _AnswerGenerator(Protocol):
    def generate_stream(self, prompt: str) -> Iterable[str]: ...


class _AssistantRequestCancelled(RuntimeError):
    pass


class AssistantService(QObject):
    """Keep local retrieval and Gemini requests off the GUI thread."""

    pending_changed = Signal(bool)
    answer_ready = Signal(object)
    answer_stream_started = Signal(object, int)
    answer_chunk_ready = Signal(str, object, int)
    answer_sentence_ready = Signal(str, object, int)
    error_occurred = Signal(str)
    request_error = Signal(str, int, int)
    conversation_cleared = Signal()

    def __init__(
        self,
        document_search: Callable[[str, int], tuple[SearchMatch, ...]],
        answer_generator: _AnswerGenerator | None = None,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        super().__init__()
        self._document_search = document_search
        self._answer_generator = answer_generator or GeminiAssistant()
        self._diagnostics = diagnostics
        self._executor = ThreadPoolExecutor(
            max_workers=MAX_CONCURRENT_ASSISTANT_REQUESTS,
            thread_name_prefix="ClassroomAI-Assistant",
        )
        self._lock = Lock()
        self._history: list[ConversationMessage] = []
        self._generation = 0
        self._pending = False
        self._pending_future: Future[AssistantReply] | None = None
        self._pending_cancel_event: Event | None = None
        self._inflight_futures: set[Future[AssistantReply]] = set()
        self._closed = False

    def ask(
        self,
        question: str,
        transcript: Iterable[TranscriptSegment],
        response_language: str = DEFAULT_LANGUAGE,
        response_style: str = DEFAULT_RESPONSE_STYLE,
        request_id: int | None = None,
        pdf_reading_enabled: bool = True,
    ) -> bool:
        normalized_question = question.strip()
        if not normalized_question:
            return False
        if len(normalized_question) > ASSISTANT_MAX_QUESTION_CHARACTERS:
            self.error_occurred.emit(
                f"Questions are limited to {ASSISTANT_MAX_QUESTION_CHARACTERS:,} characters."
            )
            return False

        with self._lock:
            if self._closed:
                failure_message = "The assistant is closed."
                generation = self._generation
                history = ()
            elif self._pending:
                failure_message = "Wait for the current answer to finish."
                generation = self._generation
                history = ()
            elif (
                len(self._inflight_futures)
                >= MAX_CONCURRENT_ASSISTANT_REQUESTS
            ):
                failure_message = (
                    "The assistant is still stopping cancelled requests. "
                    "Please retry shortly."
                )
                generation = self._generation
                history = ()
            else:
                failure_message = ""
                self._pending = True
                generation = self._generation
                history = tuple(self._history)
                cancel_event = Event()
                self._pending_cancel_event = cancel_event
        if failure_message:
            self.error_occurred.emit(failure_message)
            return False
        recent_transcript = tuple(transcript)[-ASSISTANT_MAX_TRANSCRIPT_SEGMENTS:]
        self.pending_changed.emit(True)

        try:
            future = self._executor.submit(
                self._answer_question,
                normalized_question,
                recent_transcript,
                history,
                response_language,
                response_style,
                request_id,
                generation,
                pdf_reading_enabled,
                cancel_event,
            )
        except RuntimeError as error:
            with self._lock:
                self._pending = False
                self._pending_cancel_event = None
            cancel_event.set()
            self.pending_changed.emit(False)
            self.error_occurred.emit(f"Could not start the assistant: {error}")
            return False
        with self._lock:
            accepted = generation == self._generation and not self._closed
            if accepted:
                self._pending_future = future
            self._inflight_futures.add(future)
        if not accepted:
            cancel_event.set()
            future.cancel()
        if self._diagnostics is not None:
            self._diagnostics.task_delta("assistant_request", 1)
        future.add_done_callback(
            lambda completed: self._complete_request(
                completed,
                generation,
                normalized_question,
                request_id,
            )
        )
        return True

    def clear_conversation(self) -> None:
        with self._lock:
            self._generation += 1
            self._history.clear()
            self._pending = False
            future = self._pending_future
            cancel_event = self._pending_cancel_event
            self._pending_future = None
            self._pending_cancel_event = None
        if cancel_event is not None:
            cancel_event.set()
        if future is not None:
            future.cancel()
        self.pending_changed.emit(False)
        self.conversation_cleared.emit()

    def cancel_pending(self) -> None:
        """Invalidate an answer and stop consuming its stream when it yields.

        A synchronous SDK read cannot be interrupted safely while blocked in
        ``next()``. One bounded replacement slot keeps the next turn moving;
        ``ask`` rejects work if both slots remain occupied.
        """
        with self._lock:
            if not self._pending:
                return
            self._generation += 1
            self._pending = False
            future = self._pending_future
            cancel_event = self._pending_cancel_event
            self._pending_future = None
            self._pending_cancel_event = None
        if cancel_event is not None:
            cancel_event.set()
        if future is not None:
            future.cancel()
        self.pending_changed.emit(False)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            self._pending = False
            future = self._pending_future
            cancel_event = self._pending_cancel_event
            self._pending_future = None
            self._pending_cancel_event = None
        if cancel_event is not None:
            cancel_event.set()
        if future is not None:
            future.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _answer_question(
        self,
        question: str,
        transcript: tuple[TranscriptSegment, ...],
        history: tuple[ConversationMessage, ...],
        response_language: str,
        response_style: str,
        request_id: int | None,
        generation: int,
        pdf_reading_enabled: bool,
        cancel_event: Event,
    ) -> AssistantReply:
        transcript_query = " ".join(
            segment.text for segment in transcript[-3:] if segment.text.strip()
        )
        search_query = f"{transcript_query}\n{question}".strip()
        matches: tuple[SearchMatch, ...] = ()
        if pdf_reading_enabled:
            try:
                matches = self._document_search(
                    search_query,
                    ASSISTANT_MAX_PDF_PASSAGES,
                )
            except Exception as error:
                raise RuntimeError(
                    "Could not retrieve local PDF context: "
                    f"{type(error).__name__}: {error}"
                ) from error

        if cancel_event.is_set() or not self._is_current(generation):
            raise _AssistantRequestCancelled()

        context = build_assistant_context(
            question,
            transcript,
            matches,
            history,
            response_language,
            response_style,
            max_transcript_segments=ASSISTANT_MAX_TRANSCRIPT_SEGMENTS,
            max_transcript_characters=ASSISTANT_MAX_TRANSCRIPT_CHARACTERS,
            max_pdf_passages=ASSISTANT_MAX_PDF_PASSAGES,
            max_passage_characters=ASSISTANT_MAX_PASSAGE_CHARACTERS,
            max_conversation_messages=ASSISTANT_MAX_CONVERSATION_TURNS * 2,
            max_history_characters=ASSISTANT_MAX_HISTORY_CHARACTERS,
            max_recent_history_messages=ASSISTANT_MAX_RECENT_HISTORY_MESSAGES,
            include_pdf_context=pdf_reading_enabled,
        )
        if self._diagnostics is not None:
            self._diagnostics.record_assistant_context(
                estimated_input_tokens_before=context.estimated_input_tokens_before,
                estimated_input_tokens=context.estimated_input_tokens,
                history_characters=context.history_characters,
                pdf_context_characters=context.pdf_context_characters,
                prompt_characters=context.prompt_characters,
                retrieved_passage_count=context.retrieved_passage_count,
                retained_passage_count=context.retained_passage_count,
                passage_character_limit=context.passage_character_limit,
            )
        if cancel_event.is_set() or not self._is_current(generation):
            raise _AssistantRequestCancelled()
        request_started = monotonic()
        answer_parts: list[str] = []
        chunk_count = 0
        character_count = 0
        first_chunk_ms: float | None = None
        first_sentence_ms: float | None = None
        sentence_accumulator = SentenceAccumulator()
        try:
            if cancel_event.is_set() or not self._is_current(generation):
                raise _AssistantRequestCancelled()
            self.answer_stream_started.emit(request_id, generation)
            if cancel_event.is_set() or not self._is_current(generation):
                raise _AssistantRequestCancelled()
            stream = iter(self._answer_generator.generate_stream(context.prompt))
            try:
                while not cancel_event.is_set() and self._is_current(generation):
                    try:
                        chunk = next(stream)
                    except StopIteration:
                        break
                    if cancel_event.is_set() or not self._is_current(generation):
                        raise _AssistantRequestCancelled()
                    if not chunk:
                        continue
                    if first_chunk_ms is None:
                        first_chunk_ms = (monotonic() - request_started) * 1_000
                    answer_parts.append(chunk)
                    chunk_count += 1
                    character_count += len(chunk)
                    self.answer_chunk_ready.emit(chunk, request_id, generation)
                    for sentence in sentence_accumulator.feed(chunk):
                        if first_sentence_ms is None:
                            first_sentence_ms = (
                                monotonic() - request_started
                            ) * 1_000
                        self.answer_sentence_ready.emit(
                            sentence,
                            request_id,
                            generation,
                        )
                if cancel_event.is_set() or not self._is_current(generation):
                    raise _AssistantRequestCancelled()
                for sentence in sentence_accumulator.flush():
                    if first_sentence_ms is None:
                        first_sentence_ms = (
                            monotonic() - request_started
                        ) * 1_000
                    self.answer_sentence_ready.emit(
                        sentence,
                        request_id,
                        generation,
                    )
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            answer = "".join(answer_parts)
            if not answer.strip():
                raise GeminiAssistantError(
                    "Gemini returned an empty answer. Please rephrase your question and try again."
                )
            if self._diagnostics is not None:
                self._diagnostics.record_assistant_answer_complete(
                    (monotonic() - request_started) * 1_000
                )
        except _AssistantRequestCancelled:
            raise
        except Exception as error:
            if self._diagnostics is not None:
                self._diagnostics.record_assistant_failure(
                    error,
                    duration_ms=(monotonic() - request_started) * 1_000,
                    request_id=request_id,
                    sensitive_values=(context.prompt, question),
                )
            raise
        finally:
            if self._diagnostics is not None:
                self._diagnostics.record_gemini_request(
                    (monotonic() - request_started) * 1_000,
                    operation="assistant",
                )
                self._diagnostics.record_assistant_stream(
                    first_chunk_ms=first_chunk_ms,
                    chunk_count=chunk_count,
                    character_count=character_count,
                )
                if first_sentence_ms is not None:
                    self._diagnostics.record_assistant_sentence(
                        first_sentence_ms=first_sentence_ms
                    )
        safe_answer, cited_references = _resolve_citations(
            answer,
            context.references,
        )
        return AssistantReply(
            question=question,
            answer=safe_answer,
            references=cited_references,
            request_id=request_id,
            generation=generation,
        )

    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return not self._closed and generation == self._generation

    def _complete_request(
        self,
        future: Future[AssistantReply],
        generation: int,
        question: str,
        request_id: int | None,
    ) -> None:
        if self._diagnostics is not None:
            self._diagnostics.task_delta("assistant_request", -1)
        with self._lock:
            self._inflight_futures.discard(future)
        try:
            reply = future.result()
            error_message = ""
        except _AssistantRequestCancelled:
            return
        except GeminiAssistantError as error:
            reply = None
            error_message = str(error)
        except Exception as error:
            reply = None
            error_message = f"Assistant request failed: {type(error).__name__}: {error}"

        with self._lock:
            if self._closed or generation != self._generation:
                return
            self._pending = False
            self._pending_future = None
            self._pending_cancel_event = None
            if reply is not None:
                self._history.extend(
                    (
                        ConversationMessage(role="user", content=question),
                        ConversationMessage(
                            role="assistant",
                            content=_history_answer(reply),
                        ),
                    )
                )
                max_messages = ASSISTANT_MAX_CONVERSATION_TURNS * 2
                self._history = self._history[-max_messages:]

        self.pending_changed.emit(False)
        if reply is not None:
            self.answer_ready.emit(reply)
        elif error_message:
            self.error_occurred.emit(error_message)
            if request_id is not None:
                self.request_error.emit(error_message, request_id, generation)


def _resolve_citations(
    answer: str,
    references: tuple[AssistantReference, ...],
) -> tuple[str, tuple[AssistantReference, ...]]:
    references_by_id = {reference.source_id: reference for reference in references}
    cited: list[AssistantReference] = []
    citation_numbers: dict[str, int] = {}

    def replace_marker(match: re.Match[str]) -> str:
        source_id = f"S{match.group(1)}"
        reference = references_by_id.get(source_id)
        if reference is None:
            return ""
        if source_id not in citation_numbers:
            cited.append(reference)
            citation_numbers[source_id] = len(cited)
        return f"[{citation_numbers[source_id]}]"

    safe_answer = SOURCE_MARKER_PATTERN.sub(replace_marker, answer).strip()
    safe_answer = re.sub(r"[ \t]+([,.;!?])", r"\1", safe_answer)
    safe_answer = re.sub(r"\n{3,}", "\n\n", safe_answer)
    return safe_answer, tuple(cited)


def _history_answer(reply: AssistantReply) -> str:
    if not reply.references:
        return reply.answer
    citations = "\n".join(f"- {reference.citation}" for reference in reply.references)
    return f"{reply.answer}\nPreviously cited PDF references:\n{citations}"
