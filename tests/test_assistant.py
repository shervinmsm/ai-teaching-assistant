from __future__ import annotations

from collections.abc import Callable, Iterator
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import httpx2
from PySide6.QtWidgets import QApplication

from ai.assistant import (
    AssistantService,
    SentenceAccumulator,
    _resolve_citations,
)
from ai.context import (
    AssistantReference,
    ConversationMessage,
    build_assistant_context,
)
from ai.gemini import (
    GeminiAssistant,
    GeminiAssistantError,
    _GeminiRuntime,
    _create_gemini_runtime,
)
from audio.transcription import TranscriptSegment
from config import GEMINI_ASSISTANT_MODEL
from config import ASSISTANT_REQUEST_TIMEOUT_MS
from knowledge.indexer import DocumentChunk
from knowledge.search import SearchMatch


class AssistantContextTests(unittest.TestCase):
    def test_builds_bounded_mixed_language_context_with_exact_pdf_sources(self) -> None:
        transcript = (
            TranscriptSegment(
                datetime.now(timezone.utc),
                "Mixed (فارسی + English)",
                "The professor explained انرژی in a cell.",
            ),
        )
        match = _make_match(
            name="biology.pdf",
            page_number=8,
            heading="Cellular Energy",
            text="Cells convert nutrients into usable energy.",
        )
        context = build_assistant_context(
            "این یعنی چی?",
            transcript,
            (match,),
            (ConversationMessage("user", "What did the professor say?"),),
            "Mixed (فارسی + English)",
            "Concise",
            max_transcript_segments=3,
            max_transcript_characters=200,
            max_pdf_passages=2,
            max_passage_characters=100,
            max_conversation_messages=2,
        )

        self.assertIn("The professor explained انرژی", context.prompt)
        self.assertIn("CURRENT QUESTION:\nاین یعنی چی?", context.prompt)
        self.assertIn("[S1] biology.pdf · Page 8 · Cellular Energy", context.prompt)
        self.assertEqual(context.references[0].citation, "biology.pdf · Page 8 · Cellular Energy")

    def test_resolves_only_ids_attached_to_retrieved_passages(self) -> None:
        references = (
            AssistantReference(
                "S1",
                "notes.pdf",
                4,
                "Definitions",
                "A verified passage.",
            ),
        )

        answer, used = _resolve_citations(
            "PDF says this [S1], but unsupported [S99].",
            references,
        )

        self.assertEqual(answer, "PDF says this [1], but unsupported.")
        self.assertEqual(tuple(reference.citation for reference in used), ("notes.pdf · Page 4 · Definitions",))

    def test_prompt_explicitly_handles_missing_evidence(self) -> None:
        context = build_assistant_context(
            "When was this discovered?",
            (),
            (),
            (),
            "English",
            "Concise",
            max_transcript_segments=5,
            max_transcript_characters=500,
            max_pdf_passages=3,
            max_passage_characters=500,
            max_conversation_messages=4,
        )
        self.assertIn("No recent transcript is available.", context.prompt)
        self.assertIn("No relevant PDF passages were found", context.prompt)

    def test_summarizes_old_history_and_keeps_recent_messages_intact(self) -> None:
        history = tuple(
            ConversationMessage(
                "user" if index % 2 == 0 else "assistant",
                f"Old turn {index} explains a unique fact.",
            )
            for index in range(8)
        ) + (
            ConversationMessage("user", "What is the latest question?"),
            ConversationMessage("assistant", "The latest answer stays intact."),
        )
        context = build_assistant_context(
            "Follow up",
            (),
            (),
            history,
            "English",
            "Concise",
            max_transcript_segments=5,
            max_transcript_characters=500,
            max_pdf_passages=3,
            max_passage_characters=500,
            max_conversation_messages=10,
            max_history_characters=400,
            max_recent_history_messages=2,
        )

        self.assertIn("Earlier conversation summary:", context.prompt)
        self.assertIn("User: What is the latest question?", context.prompt)
        self.assertIn(
            "Assistant: The latest answer stays intact.",
            context.prompt,
        )
        self.assertLess(context.history_characters, 400)
        self.assertLess(context.estimated_input_tokens, context.estimated_input_tokens_before)

    def test_history_summary_omits_content_already_in_pdf_context(self) -> None:
        match = _make_match(
            name="biology.pdf",
            page_number=8,
            heading="Cellular Energy",
            text="Cells convert nutrients into usable energy for the cell.",
        )
        context = build_assistant_context(
            "How is energy used?",
            (),
            (match,),
            (
                ConversationMessage(
                    "assistant",
                    "Cells convert nutrients into usable energy for the cell.",
                ),
            ),
            "English",
            "Concise",
            max_transcript_segments=5,
            max_transcript_characters=500,
            max_pdf_passages=1,
            max_passage_characters=500,
            max_conversation_messages=1,
            max_history_characters=400,
            max_recent_history_messages=0,
        )

        self.assertEqual(context.history_characters, 0)

    def test_near_duplicate_pdf_passages_preserve_citation_references(self) -> None:
        first = _make_match(
            name="first.pdf",
            page_number=3,
            heading="Energy",
            text="Cells convert nutrients into usable energy for the cell.",
        )
        second = _make_match(
            name="second.pdf",
            page_number=9,
            heading="Energy",
            text="Cells convert nutrients into usable energy for cells.",
        )
        context = build_assistant_context(
            "How is energy used?",
            (),
            (first, second),
            (),
            "English",
            "Concise",
            max_transcript_segments=5,
            max_transcript_characters=500,
            max_pdf_passages=2,
            max_passage_characters=500,
            max_conversation_messages=2,
        )

        self.assertEqual(len(context.references), 2)
        self.assertIn("[S2] second.pdf · Page 9 · Energy", context.prompt)
        self.assertIn("Near-duplicate of [S1]", context.prompt)
        answer, used = _resolve_citations(
            "The second source says this [S2].",
            context.references,
        )
        self.assertEqual(answer, "The second source says this [1].")
        self.assertEqual(used[0].citation, "second.pdf · Page 9 · Energy")

    def test_passage_limits_preserve_metadata_and_citation_resolution(self) -> None:
        for passage_limit in (1_200, 1_600):
            with self.subTest(passage_limit=passage_limit):
                match = _make_match(
                    name="biology.pdf",
                    page_number=8,
                    heading="Cellular Energy",
                    text="Cellular energy is produced by cells. " * 60,
                )
                context = build_assistant_context(
                    "How is energy produced?",
                    (),
                    (match,),
                    (),
                    "English",
                    "Concise",
                    max_transcript_segments=5,
                    max_transcript_characters=500,
                    max_pdf_passages=5,
                    max_passage_characters=passage_limit,
                    max_conversation_messages=2,
                )

                self.assertEqual(context.retrieved_passage_count, 1)
                self.assertEqual(context.retained_passage_count, 1)
                self.assertEqual(context.passage_character_limit, passage_limit)
                self.assertLessEqual(
                    len(context.references[0].excerpt),
                    passage_limit + 1,
                )
                self.assertIn(
                    "[S1] biology.pdf · Page 8 · Cellular Energy",
                    context.prompt,
                )
                answer, used = _resolve_citations(
                    "Cells produce usable energy [S1].",
                    context.references,
                )
                self.assertEqual(answer, "Cells produce usable energy [1].")
                self.assertEqual(
                    used[0].citation,
                    "biology.pdf · Page 8 · Cellular Energy",
                )

    def test_exact_duplicate_passages_are_not_retained(self) -> None:
        first = _make_match(
            name="biology.pdf",
            page_number=8,
            heading="Cellular Energy",
            text="Cells produce usable energy.",
        )
        duplicate = _make_match(
            name="biology.pdf",
            page_number=8,
            heading="Cellular Energy",
            text="A duplicate page excerpt.",
        )
        context = build_assistant_context(
            "How is energy produced?",
            (),
            (first, duplicate),
            (),
            "English",
            "Concise",
            max_transcript_segments=5,
            max_transcript_characters=500,
            max_pdf_passages=5,
            max_passage_characters=1_200,
            max_conversation_messages=2,
        )

        self.assertEqual(context.retrieved_passage_count, 2)
        self.assertEqual(context.retained_passage_count, 1)
        self.assertEqual(len(context.references), 1)


class GeminiAssistantTests(unittest.TestCase):
    def test_loads_api_key_from_project_env_without_exposing_it(self) -> None:
        fake_client = Mock()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-a-secret"}),
            patch("dotenv.load_dotenv") as load_dotenv,
            patch("google.genai.Client", return_value=fake_client) as client_factory,
        ):
            runtime = _create_gemini_runtime()

        self.assertIs(runtime.client, fake_client)
        load_dotenv.assert_called_once_with(
            Path(__file__).resolve().parents[1] / ".env",
            override=False,
        )
        self.assertEqual(
            client_factory.call_args.kwargs["api_key"],
            "test-key-not-a-secret",
        )
        self.assertEqual(
            client_factory.call_args.kwargs["http_options"].timeout,
            ASSISTANT_REQUEST_TIMEOUT_MS,
        )
        self.assertEqual(ASSISTANT_REQUEST_TIMEOUT_MS, 90_000)
        self.assertNotIn("test-key-not-a-secret", repr(runtime))

    def test_uses_official_genai_sdk_and_current_flash_model(self) -> None:
        from google.genai import types

        client = Mock()
        client.models.generate_content_stream.return_value = iter(
            (
                Mock(text="A "),
                Mock(text="concise answer."),
            )
        )
        runtime = _GeminiRuntime(client=client, types=types)
        assistant = GeminiAssistant(client_factory=lambda: runtime)

        answer = assistant.generate("question context")

        self.assertEqual(answer, "A concise answer.")
        request = client.models.generate_content_stream.call_args.kwargs
        self.assertEqual(request["model"], GEMINI_ASSISTANT_MODEL)
        self.assertEqual(request["contents"], "question context")
        self.assertEqual(request["config"].max_output_tokens, 1_200)
        self.assertTrue(request["config"].system_instruction)

    def test_reports_quota_and_empty_response_errors(self) -> None:
        from google.genai import types

        client = Mock()
        client.models.generate_content_stream.side_effect = RuntimeError(
            "429 RESOURCE_EXHAUSTED"
        )
        runtime = _GeminiRuntime(client=client, types=types)
        with self.assertRaisesRegex(GeminiAssistantError, "quota limit"):
            GeminiAssistant(client_factory=lambda: runtime).generate("question")

        client.models.generate_content_stream.side_effect = None
        client.models.generate_content_stream.return_value = iter(
            (Mock(text=""),)
        )
        with self.assertRaisesRegex(GeminiAssistantError, "empty answer"):
            GeminiAssistant(client_factory=lambda: runtime).generate("question")

    def test_stream_failure_after_a_chunk_is_reported(self) -> None:
        from google.genai import types

        client = Mock()

        def interrupted_stream() -> Iterator[object]:
            yield Mock(text="Partial ")
            raise RuntimeError("503 service unavailable")

        client.models.generate_content_stream.return_value = interrupted_stream()
        runtime = _GeminiRuntime(client=client, types=types)
        chunks: list[str] = []
        with self.assertRaisesRegex(GeminiAssistantError, "Could not reach Gemini"):
            chunks.extend(
                GeminiAssistant(client_factory=lambda: runtime).generate_stream(
                    "question"
                )
            )
        self.assertEqual(chunks, ["Partial "])

    def test_read_timeout_preserves_original_exception_and_user_message(self) -> None:
        from google.genai import types

        client = Mock()
        client.models.generate_content_stream.side_effect = httpx2.ReadTimeout(
            "The read operation timed out"
        )
        runtime = _GeminiRuntime(client=client, types=types)

        with self.assertRaises(GeminiAssistantError) as raised:
            GeminiAssistant(client_factory=lambda: runtime).generate("question")

        self.assertEqual(
            str(raised.exception),
            "Could not reach Gemini. Check your internet connection and try again.",
        )
        self.assertIsInstance(raised.exception.__cause__, httpx2.ReadTimeout)
        self.assertEqual(
            str(raised.exception.__cause__),
            "The read operation timed out",
        )


class AssistantServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        application = QApplication.instance()
        cls.application = (
            application if isinstance(application, QApplication) else QApplication([])
        )

    def test_sentence_accumulator_handles_boundaries_across_chunks(self) -> None:
        accumulator = SentenceAccumulator()
        self.assertEqual(
            accumulator.feed("Hello J."),
            (),
        )
        self.assertEqual(
            accumulator.feed(" Smith. The value is 3.14"),
            ("Hello J. Smith.",),
        )
        self.assertEqual(
            accumulator.feed(" now! Is Dr. Rivera ready?"),
            ("The value is 3.14 now!", "Is Dr. Rivera ready?"),
        )
        self.assertEqual(accumulator.flush(), ())

    def test_sentence_accumulator_handles_no_space_after_exclamation(self) -> None:
        accumulator = SentenceAccumulator()
        self.assertEqual(
            accumulator.feed("Stop!Next sentence."),
            ("Stop!", "Next sentence."),
        )
        self.assertEqual(accumulator.flush(), ())

    def test_sentence_accumulator_handles_multiple_sentences_and_flushes(self) -> None:
        accumulator = SentenceAccumulator()
        self.assertEqual(
            accumulator.feed(
                "First sentence. Second sentence! Third sentence? "
                "This is still incomplete"
            ),
            (
                "First sentence.",
                "Second sentence!",
                "Third sentence?",
            ),
        )
        self.assertEqual(
            accumulator.flush(),
            ("This is still incomplete",),
        )
        self.assertEqual(accumulator.flush(), ())

    def test_answers_english_persian_followups_and_clears_history(self) -> None:
        match = _make_match(
            name="biology.pdf",
            page_number=8,
            heading="Cellular Energy",
            text="Cells convert nutrients into usable energy.",
        )
        generator = _FakeAnswerGenerator(
            [
                "Lecture: professor connected it to energy. PDF: Cells use nutrients [S1].",
                "The professor's point was about usable energy [S1].",
                "The supplied material does not establish a discovery date.",
            ]
        )

        def find_passages(query: str, limit: int) -> tuple[SearchMatch, ...]:
            del query, limit
            return (match,)

        service = AssistantService(
            document_search=find_passages,
            answer_generator=generator,
        )
        replies = []
        chunks: list[str] = []
        errors: list[str] = []

        def record_chunk(
            chunk: str,
            request_id: int | None,
            generation: int,
        ) -> None:
            del request_id, generation
            chunks.append(chunk)

        service.answer_ready.connect(replies.append)
        service.answer_chunk_ready.connect(record_chunk)
        service.error_occurred.connect(errors.append)
        transcript = (
            TranscriptSegment(
                datetime.now(timezone.utc),
                "Persian (فارسی)",
                "انرژی برای سلول مهم است",
            ),
        )
        try:
            self.assertTrue(
                service.ask(
                    "How is انرژی used?",
                    transcript,
                    "Mixed (فارسی + English)",
                    "Concise",
                )
            )
            self.assertTrue(_wait_for(self.application, lambda: len(replies) == 1))
            self.assertEqual(replies[0].references[0].page_number, 8)
            self.assertIn("[1]", replies[0].answer)
            self.assertIn("[S1]", "".join(chunks))
            self.assertIn("[1]", replies[0].answer)

            self.assertTrue(
                service.ask(
                    "یعنی چی؟",
                    transcript,
                    "Persian (فارسی)",
                    "Balanced",
                )
            )
            self.assertTrue(_wait_for(self.application, lambda: len(replies) == 2))
            self.assertIn("CURRENT QUESTION:\nیعنی چی؟", generator.prompts[1])
            self.assertIn("How is انرژی used?", generator.prompts[1])
            self.assertIn("Previously cited PDF references", generator.prompts[1])

            service.clear_conversation()
            self.assertTrue(
                service.ask(
                    "When was this discovered?",
                    (),
                    "English",
                    "Concise",
                )
            )
            self.assertTrue(_wait_for(self.application, lambda: len(replies) == 3))
            self.assertIn("(No earlier conversation.)", generator.prompts[2])
            self.assertEqual(errors, [])
        finally:
            service.shutdown()

    def test_surfaces_local_search_failures_without_calling_gemini(self) -> None:
        generator = _FakeAnswerGenerator(["should not be used"])

        def fail_search(query: str, limit: int) -> tuple[SearchMatch, ...]:
            del query, limit
            raise OSError("database unavailable")

        service = AssistantService(
            document_search=fail_search,
            answer_generator=generator,
        )
        errors: list[str] = []
        service.error_occurred.connect(errors.append)
        try:
            self.assertTrue(service.ask("Question", ()))
            self.assertTrue(_wait_for(self.application, lambda: bool(errors)))
            self.assertIn("Could not retrieve local PDF context", errors[0])
            self.assertEqual(generator.prompts, [])
        finally:
            service.shutdown()

    def test_pdf_context_can_be_disabled_without_searching(self) -> None:
        generator = _FakeAnswerGenerator(["A direct answer."])

        def fail_search(query: str, limit: int) -> tuple[SearchMatch, ...]:
            del query, limit
            raise AssertionError("PDF search should not run")

        service = AssistantService(
            document_search=fail_search,
            answer_generator=generator,
        )
        replies: list[AssistantReply] = []
        service.answer_ready.connect(replies.append)
        try:
            self.assertTrue(
                service.ask(
                    "What is 2 + 2?",
                    (),
                    pdf_reading_enabled=False,
                )
            )
            self.assertTrue(_wait_for(self.application, lambda: bool(replies)))
            self.assertEqual(replies[0].answer, "A direct answer.")
            self.assertNotIn("RETRIEVED PDF PASSAGES", generator.prompts[0])
            self.assertIn(
                "CURRENT QUESTION:\nWhat is 2 + 2?",
                generator.prompts[0],
            )
        finally:
            service.shutdown()

    def test_cancelled_stream_does_not_emit_a_stale_reply_or_error(self) -> None:
        generator = _BlockingAnswerGenerator()

        def find_passages(query: str, limit: int) -> tuple[SearchMatch, ...]:
            del query, limit
            return ()

        service = AssistantService(
            document_search=find_passages,
            answer_generator=generator,
        )
        replies: list[object] = []
        errors: list[str] = []
        service.answer_ready.connect(replies.append)
        service.error_occurred.connect(errors.append)
        try:
            self.assertTrue(service.ask("Question", ()))
            self.assertTrue(generator.started.wait(timeout=2.0))
            future = service._pending_future
            assert future is not None
            service.cancel_pending()
            generator.release.set()
            self.assertTrue(
                _wait_for(
                    self.application,
                    future.done,
                    timeout=2.0,
                )
            )
            sleep(0.1)
            self.assertEqual(replies, [])
            self.assertEqual(errors, [])
        finally:
            generator.release.set()
            service.shutdown()

    def test_generation_error_after_sentence_does_not_emit_stale_answer(self) -> None:
        sentences: list[str] = []
        replies: list[AssistantReply] = []
        errors: list[str] = []
        service = AssistantService(
            document_search=lambda query, limit: (),
            answer_generator=_SentenceThenErrorGenerator(),
        )
        service.answer_sentence_ready.connect(
            lambda sentence, request_id, generation: sentences.append(sentence)
        )
        service.answer_ready.connect(replies.append)
        service.error_occurred.connect(errors.append)
        try:
            self.assertTrue(service.ask("Break", (), request_id=9))
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: bool(errors),
                    timeout=2.0,
                )
            )
            self.assertEqual(sentences, ["First before failure."])
            self.assertEqual(replies, [])
        finally:
            service.shutdown()

    def test_first_complete_sentence_is_emitted_before_generation_finishes(self) -> None:
        generator = _SentenceThenBlockGenerator()
        sentences: list[str] = []
        replies: list[AssistantReply] = []
        service = AssistantService(
            document_search=lambda query, limit: (),
            answer_generator=generator,
        )
        service.answer_sentence_ready.connect(
            lambda sentence, request_id, generation: sentences.append(sentence)
        )
        service.answer_ready.connect(replies.append)
        try:
            self.assertTrue(
                service.ask("Explain it", (), request_id=7)
            )
            self.assertTrue(generator.started.wait(timeout=2.0))
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: len(sentences) == 1,
                    timeout=2.0,
                )
            )
            self.assertEqual(sentences, ["First complete sentence."])
            self.assertEqual(replies, [])
            generator.release.set()
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: bool(replies),
                    timeout=2.0,
                )
            )
            self.assertEqual(
                sentences,
                ["First complete sentence.", "Second complete sentence."],
            )
        finally:
            generator.release.set()
            service.shutdown()

    def test_interruptions_bound_workers_and_reject_when_both_streams_are_stuck(self) -> None:
        generator = _RepeatedBlockingAnswerGenerator()
        service = AssistantService(
            document_search=lambda query, limit: (),
            answer_generator=generator,
        )
        chunks: list[tuple[str, int | None, int]] = []
        replies: list[AssistantReply] = []
        errors: list[str] = []
        service.answer_chunk_ready.connect(
            lambda chunk, request_id, generation: chunks.append(
                (chunk, request_id, generation)
            )
        )
        service.answer_ready.connect(replies.append)
        service.error_occurred.connect(errors.append)
        try:
            self.assertTrue(service.ask("First", (), request_id=1))
            self.assertTrue(generator.started[0].wait(timeout=2.0))
            service.cancel_pending()

            self.assertTrue(service.ask("Second", (), request_id=2))
            self.assertTrue(generator.started[1].wait(timeout=2.0))
            service.cancel_pending()

            self.assertFalse(service.ask("Third", (), request_id=3))
            self.assertTrue(
                any("retry shortly" in error for error in errors)
            )

            generator.release[1].set()
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: len(service._inflight_futures) == 1,
                )
            )
            self.assertTrue(service.ask("Replacement", (), request_id=4))
            self.assertTrue(generator.started[2].wait(timeout=2.0))
            generator.release[2].set()
            self.assertTrue(
                _wait_for(self.application, lambda: len(replies) == 1)
            )

            generator.release[0].set()
            self.assertTrue(
                _wait_for(
                    self.application,
                    lambda: not service._inflight_futures,
                )
            )
            self.assertEqual([reply.request_id for reply in replies], [4])
            self.assertEqual(
                [(chunk, request_id) for chunk, request_id, _ in chunks],
                [("Answer 2", 4)],
            )
            self.assertLessEqual(generator.maximum_active, 2)
        finally:
            for release in generator.release:
                release.set()
            service.shutdown()


def _make_match(
    *,
    name: str,
    page_number: int,
    heading: str,
    text: str,
) -> SearchMatch:
    return SearchMatch(
        chunk=DocumentChunk(
            chunk_id=f"{name}:{page_number}:1",
            document_path=str(Path(name)),
            document_name=name,
            page_number=page_number,
            heading=heading,
            text=text,
        ),
        score=1.0,
    )


def _wait_for(
    application: QApplication,
    predicate: Callable[[], bool],
    timeout: float = 5.0,
) -> bool:
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        application.processEvents()
        if predicate():
            return True
        sleep(0.01)
    application.processEvents()
    return predicate()


class _FakeAnswerGenerator:
    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def generate_stream(self, prompt: str) -> Iterator[str]:
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        midpoint = len(answer) // 2
        yield answer[:midpoint]
        yield answer[midpoint:]


class _BlockingAnswerGenerator:
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        del prompt
        self.started.set()
        self.release.wait(timeout=2.0)
        yield "Stale answer"


class _RepeatedBlockingAnswerGenerator:
    def __init__(self) -> None:
        self.started = [Event(), Event(), Event()]
        self.release = [Event(), Event(), Event()]
        self._lock = Lock()
        self._calls = 0
        self._active = 0
        self.maximum_active = 0

    def generate_stream(self, prompt: str) -> Iterator[str]:
        del prompt
        with self._lock:
            index = self._calls
            self._calls += 1
            self._active += 1
            self.maximum_active = max(self.maximum_active, self._active)
        try:
            self.started[index].set()
            self.release[index].wait(timeout=5.0)
            yield f"Answer {index}"
        finally:
            with self._lock:
                self._active -= 1


class _SentenceThenErrorGenerator:
    def generate_stream(self, prompt: str) -> Iterator[str]:
        del prompt
        yield "First before failure."
        raise RuntimeError("generation failed")


class _SentenceThenBlockGenerator:
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def generate_stream(self, prompt: str) -> Iterator[str]:
        del prompt
        yield "First complete "
        yield "sentence."
        self.started.set()
        self.release.wait(timeout=2.0)
        yield " Second complete sentence."


if __name__ == "__main__":
    unittest.main()
