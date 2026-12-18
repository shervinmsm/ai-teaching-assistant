from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import pymupdf
from PySide6.QtWidgets import QApplication

from audio.transcription import TranscriptSegment
from knowledge.database import DocumentDatabase, database_connection, initialize_database
from knowledge.indexer import DocumentChunk, DocumentIndexer, DocumentInfo
from knowledge.manager import DocumentLibrary
from knowledge.pdf_reader import extract_pdf_pages
from knowledge.search import LocalDocumentSearch, SQLiteDocumentSearch, tokenize
from knowledge.vision import (
    GeminiPageAnalyzer,
    RenderedPdfPage,
    VISION_MODEL,
    VISION_PROMPT,
    VisionAnalysisError,
    VisionPageAnalysis,
    VisionPageCache,
)

PERSIAN_FONT = Path(r"C:\Windows\Fonts\arial.ttf")


def _create_pdf(path: Path, pages: tuple[tuple[str, str], ...]) -> None:
    document = pymupdf.open()
    try:
        for heading, body in pages:
            page = document.new_page()
            page.insert_text(
                (72, 72),
                heading,
                fontname="arial",
                fontfile=str(PERSIAN_FONT),
                fontsize=18,
            )
            if body:
                page.insert_text(
                    (72, 112),
                    body,
                    fontname="arial",
                    fontfile=str(PERSIAN_FONT),
                )
        document.save(path)
    finally:
        document.close()


class PdfReaderTests(unittest.TestCase):
    def test_extracts_one_based_pages_and_detects_scanned_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "course.pdf"
            document = pymupdf.open()
            try:
                text_page = document.new_page()
                text_page.insert_text(
                    (72, 72),
                    "Photosynthesis",
                    fontname="arial",
                    fontfile=str(PERSIAN_FONT),
                    fontsize=18,
                )
                text_page.insert_text(
                    (72, 112),
                    "Chlorophyll captures light energy in plant cells.",
                )
                scanned_page = document.new_page()
                image = pymupdf.Pixmap(
                    pymupdf.csRGB,
                    pymupdf.IRect(0, 0, 10, 10),
                    False,
                )
                image.clear_with(255)
                scanned_page.insert_image(
                    scanned_page.rect,
                    stream=image.tobytes("png"),
                )
                document.save(path)
            finally:
                document.close()

            pages = extract_pdf_pages(path)
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0].page_number, 1)
            self.assertIn("Chlorophyll captures", pages[0].text)
            self.assertIn("Photosynthesis", pages[0].headings)
            self.assertEqual(pages[1].page_number, 2)
            self.assertTrue(pages[1].requires_ocr)


class DocumentIndexAndSearchTests(unittest.TestCase):
    def test_indexes_two_pdfs_and_searches_english_persian_and_transcript(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            biology_pdf = root / "biology.pdf"
            notes_pdf = root / "lecture-notes.pdf"
            _create_pdf(
                biology_pdf,
                (
                    (
                        "Photosynthesis",
                        "Chlorophyll captures light energy in plant cells.",
                    ),
                    (
                        "Cellular respiration",
                        "کلروفیل انرژی نور را جذب می‌کند",
                    ),
                ),
            )
            _create_pdf(
                notes_pdf,
                (("Energy transfer", "Energy moves through a food chain."),),
            )

            snapshot = DocumentIndexer(root / "index.json").index_documents(
                (biology_pdf, notes_pdf)
            )
            self.assertEqual(len(snapshot.documents), 2)
            self.assertEqual(snapshot.indexed_count, 2)
            self.assertEqual(
                {(chunk.document_name, chunk.page_number) for chunk in snapshot.chunks},
                {
                    ("biology.pdf", 1),
                    ("biology.pdf", 2),
                    ("lecture-notes.pdf", 1),
                },
            )

            search = LocalDocumentSearch()
            english_matches = search.search("chlorophyll light", snapshot.chunks)
            self.assertEqual(english_matches[0].chunk.document_name, "biology.pdf")
            self.assertEqual(english_matches[0].chunk.page_number, 1)
            self.assertEqual(english_matches[0].chunk.heading, "Photosynthesis")

            persian_matches = search.search("انرژی نور", snapshot.chunks)
            self.assertEqual(persian_matches[0].chunk.document_name, "biology.pdf")
            self.assertEqual(persian_matches[0].chunk.page_number, 2)
            self.assertIn("cellular", tokenize("Cellular"))

            lecture_segments = (
                TranscriptSegment(
                    timestamp=datetime.now(timezone.utc),
                    language="English",
                    text="The professor explains chlorophyll and light energy.",
                ),
            )
            query = " ".join(segment.text for segment in lecture_segments)
            transcript_matches = search.search(query, snapshot.chunks)
            self.assertEqual(
                transcript_matches[0].chunk.heading,
                "Photosynthesis",
            )

    def test_reuses_unchanged_pdfs_without_reextracting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths = (root / "one.pdf", root / "two.pdf")
            for path, heading in zip(paths, ("One", "Two")):
                _create_pdf(path, ((heading, f"Topic {heading} content."),))

            extractor = Mock(wraps=extract_pdf_pages)
            indexer = DocumentIndexer(root / "index.json", page_extractor=extractor)
            first = indexer.index_documents(paths)
            second = indexer.index_documents(paths)

            self.assertEqual(first.indexed_count, 2)
            self.assertEqual(second.indexed_count, 0)
            self.assertEqual(second.reused_count, 2)
            self.assertEqual(extractor.call_count, 2)

            _create_pdf(paths[0], (("Updated topic", "New indexed content."),))
            changed = indexer.index_documents(paths)
            self.assertEqual(changed.indexed_count, 1)
            self.assertEqual(changed.reused_count, 1)
            self.assertEqual(extractor.call_count, 3)

    def test_multiple_headings_on_one_page_keep_their_own_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "sections.pdf"
            document = pymupdf.open()
            try:
                page = document.new_page()
                page.insert_text(
                    (72, 72),
                    "Overview",
                    fontname="arial",
                    fontfile=str(PERSIAN_FONT),
                    fontsize=18,
                )
                page.insert_text((72, 108), "First section discusses cells.")
                page.insert_text(
                    (72, 152),
                    "Key Terms",
                    fontname="arial",
                    fontfile=str(PERSIAN_FONT),
                    fontsize=18,
                )
                page.insert_text((72, 188), "Second section discusses chlorophyll.")
                document.save(path)
            finally:
                document.close()

            snapshot = DocumentIndexer(
                Path(temporary_directory) / "index.json"
            ).index_documents((path,))
            headings = [chunk.heading for chunk in snapshot.chunks]
            self.assertEqual(headings, ["Overview", "Key Terms"])

    def test_library_adds_searches_and_removes_a_pdf_in_background(self) -> None:
        app_instance = QApplication.instance()
        application = (
            app_instance
            if isinstance(app_instance, QApplication)
            else QApplication([])
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents_directory = root / "documents"
            documents_directory.mkdir()
            source = root / "outside.pdf"
            _create_pdf(source, (("Motion", "Newton laws describe motion and force."),))
            library = DocumentLibrary(
                documents_directory,
                indexer=DocumentIndexer(root / "index.json"),
            )
            document_updates: list[tuple[object, ...]] = []
            match_updates: list[tuple[object, ...]] = []
            library.documents_changed.connect(document_updates.append)
            library.matches_changed.connect(match_updates.append)

            try:
                library.add_pdfs([str(source)])
                self.assertTrue(
                    _wait_until(
                        application,
                        lambda: bool(document_updates)
                        and len(document_updates[-1]) == 1,
                    )
                )
                info = document_updates[-1][0]
                self.assertIsInstance(info, DocumentInfo)
                assert isinstance(info, DocumentInfo)
                managed_path = Path(info.path)
                self.assertTrue(managed_path.is_file())
                library.add_pdfs([str(source)])
                self.assertTrue(
                    _wait_until(
                        application,
                        lambda: len(document_updates) >= 2
                        and len(document_updates[-1]) == 1,
                    )
                )
                self.assertEqual(len(tuple(documents_directory.glob("*.pdf"))), 1)
                library.search("Newton force", limit=3)
                self.assertTrue(
                    _wait_until(
                        application,
                        lambda: bool(library.get_relevant_passages()),
                    )
                )
                self.assertEqual(
                    library.get_relevant_passages()[0].chunk.heading,
                    "Motion",
                )

                library.remove_pdf(str(managed_path))
                self.assertTrue(
                    _wait_until(
                        application,
                        lambda: len(document_updates) >= 2
                        and len(document_updates[-1]) == 0,
                    )
                )
                self.assertFalse(managed_path.exists())
                self.assertEqual(
                    SQLiteDocumentSearch(root / "index.json").search("Newton"),
                    (),
                )
            finally:
                library.close()

    def test_persian_words_are_normalized_for_search(self) -> None:
        chunk = DocumentChunk(
            chunk_id="lesson.pdf:1:1",
            document_path="lesson.pdf",
            document_name="lesson.pdf",
            page_number=1,
            heading="Energy",
            text="كربوهيدرات و انرژى",
        )
        matches = LocalDocumentSearch().search("کربوهیدرات انرژی", (chunk,))
        self.assertEqual(len(matches), 1)


class GeminiVisionIndexTests(unittest.TestCase):
    def test_scanned_page_requires_approval_then_caches_vision_search_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "scanned-course.pdf"
            _create_scanned_pdf(path)
            analyzer = _FakeVisionAnalyzer()
            page_cache = VisionPageCache(root / "vision-cache")
            indexer = DocumentIndexer(
                root / "index.json",
                vision_cache=page_cache,
                vision_analyzer_factory=lambda: analyzer,
            )

            plan = indexer.prepare_vision_index((path,))
            self.assertEqual(len(plan.uncached_pages), 1)
            self.assertGreater(plan.estimated_cost_usd, 0)
            self.assertEqual(analyzer.calls, [])

            snapshot = indexer.index_documents(
                (path,),
                vision_approved=True,
                vision_plan=plan,
            )
            self.assertEqual(len(analyzer.calls), 1)
            self.assertEqual(snapshot.vision_analyzed_count, 1)
            self.assertEqual(snapshot.vision_input_tokens, 100)
            self.assertEqual(snapshot.vision_output_tokens, 50)
            self.assertEqual(snapshot.documents[0].vision_page_count, 1)
            self.assertEqual(snapshot.documents[0].ocr_pages, ())
            self.assertEqual(snapshot.chunks[0].document_name, path.name)
            self.assertEqual(snapshot.chunks[0].page_number, 1)
            initialize_database(root / "index.json")
            database = DocumentDatabase(root / "index.json")
            with database_connection(root / "index.json") as connection:
                cached_document = database.get_document(connection, path)
                self.assertIsNotNone(cached_document)
                assert cached_document is not None
                cached_page = database.get_page(
                    connection,
                    int(cached_document["document_id"]),
                    1,
                )
            self.assertIsNotNone(cached_page)
            assert cached_page is not None
            self.assertEqual(cached_page["status"], "ready")
            self.assertEqual(cached_page["source"], "gemini")
            self.assertIn("کلروفیل", cached_page["original_text"])
            self.assertEqual(
                cached_page["ai_summary"],
                "Photosynthesis converts light energy.",
            )
            self.assertNotIn("Photosynthesis converts", cached_page["original_text"])
            self.assertEqual(cached_page["page_number"], 1)
            self.assertEqual(cached_page["input_tokens"], 100)

            search = SQLiteDocumentSearch(root / "index.json")
            matches = search.search("کلروفیل نور", snapshot.chunks)
            self.assertEqual(matches[0].chunk.page_number, 1)
            self.assertIn("Photosynthesis", matches[0].chunk.heading or "")
            self.assertIn("Table with cells", matches[0].chunk.text)
            summary_matches = search.search("converts", limit=3)
            self.assertEqual(summary_matches[0].chunk.page_number, 1)

            second_indexer = DocumentIndexer(
                root / "index.json",
                vision_cache=page_cache,
                vision_analyzer_factory=lambda: analyzer,
            )
            cached_plan = second_indexer.prepare_vision_index((path,))
            self.assertEqual(cached_plan.uncached_pages, ())
            self.assertEqual(cached_plan.cached_page_count, 1)
            cached = second_indexer.index_documents(
                (path,),
                vision_plan=cached_plan,
            )
            self.assertEqual(cached.vision_reused_count, 1)
            self.assertEqual(len(analyzer.calls), 1)

    def test_sends_scanned_pages_in_bounded_batches_and_caches_each_page(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "six-page-course.pdf"
            _create_scanned_pdf(path, page_count=6)
            analyzer = _FakeVisionAnalyzer()
            indexer = DocumentIndexer(
                root / "index.json",
                vision_cache=VisionPageCache(root / "vision-cache"),
                vision_analyzer_factory=lambda: analyzer,
            )
            plan = indexer.prepare_vision_index((path,))
            self.assertEqual(plan.batch_count, 2)
            snapshot = indexer.index_documents(
                (path,),
                vision_approved=True,
                vision_plan=plan,
            )

            self.assertEqual(analyzer.calls, [5, 1])
            self.assertEqual(snapshot.vision_analyzed_count, 6)
            self.assertEqual(
                [chunk.page_number for chunk in snapshot.chunks],
                [1, 2, 3, 4, 5, 6],
            )
            with database_connection(root / "index.json") as connection:
                document = DocumentDatabase(root / "index.json").get_document(
                    connection,
                    path,
                )
                self.assertIsNotNone(document)
                assert document is not None
                pages = DocumentDatabase(root / "index.json").get_pages(
                    connection,
                    int(document["document_id"]),
                )
            self.assertEqual(sorted(pages), [1, 2, 3, 4, 5, 6])
            self.assertTrue(all(page["original_text"] for page in pages.values()))

    def test_reprocesses_only_changed_scanned_pages_and_searches_persistently(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "incremental-course.pdf"
            _create_scanned_pdf(path, page_count=3)
            analyzer = _FakeVisionAnalyzer()
            database_path = root / "document_cache.db"
            indexer = DocumentIndexer(
                database_path,
                vision_cache=VisionPageCache(root / "legacy-cache"),
                vision_analyzer_factory=lambda: analyzer,
            )
            initial_plan = indexer.prepare_vision_index((path,))
            indexer.index_documents(
                (path,),
                vision_approved=True,
                vision_plan=initial_plan,
            )

            _create_scanned_pdf(path, page_count=3, marked_pages=(2,))
            changed_plan = indexer.prepare_vision_index((path,))

            self.assertEqual(
                [page.page_number for page in changed_plan.uncached_pages],
                [2],
            )
            changed_snapshot = indexer.index_documents(
                (path,),
                vision_approved=True,
                vision_plan=changed_plan,
            )
            self.assertEqual(analyzer.calls, [3, 1])
            self.assertEqual(changed_snapshot.vision_analyzed_count, 1)
            self.assertEqual(changed_snapshot.vision_reused_count, 2)

            persistent_search = SQLiteDocumentSearch(database_path)
            matches = persistent_search.search("converts", limit=3)
            self.assertEqual(len(matches), 3)
            self.assertTrue(
                all(match.chunk.document_name == path.name for match in matches)
            )
            self.assertEqual(
                {match.chunk.page_number for match in matches},
                {1, 2, 3},
            )

    def test_declining_vision_does_not_send_pages_or_cache_an_incomplete_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "scanned-course.pdf"
            _create_scanned_pdf(path)
            analyzer = _FakeVisionAnalyzer()
            indexer = DocumentIndexer(
                root / "index.json",
                vision_cache=VisionPageCache(root / "vision-cache"),
                vision_analyzer_factory=lambda: analyzer,
            )
            plan = indexer.prepare_vision_index((path,))

            snapshot = indexer.index_documents(
                (path,),
                vision_plan=plan,
                vision_approved=False,
            )

            self.assertEqual(analyzer.calls, [])
            self.assertEqual(snapshot.documents[0].ocr_pages, (1,))
            self.assertEqual(snapshot.chunks, ())
            retry_plan = indexer.prepare_vision_index((path,))
            self.assertEqual(len(retry_plan.uncached_pages), 1)

    def test_document_library_waits_for_confirmation_before_analyzing(self) -> None:
        app_instance = QApplication.instance()
        application = (
            app_instance
            if isinstance(app_instance, QApplication)
            else QApplication([])
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            documents_directory = root / "documents"
            documents_directory.mkdir()
            _create_scanned_pdf(documents_directory / "scanned.pdf")
            analyzer = _FakeVisionAnalyzer()
            library = DocumentLibrary(
                documents_directory,
                indexer=DocumentIndexer(
                    root / "index.json",
                    vision_cache=VisionPageCache(root / "vision-cache"),
                    vision_analyzer_factory=lambda: analyzer,
                ),
            )
            plans: list[object] = []
            document_updates: list[tuple[object, ...]] = []
            library.vision_confirmation_requested.connect(plans.append)
            library.documents_changed.connect(document_updates.append)
            try:
                library.scan_documents()
                self.assertTrue(
                    _wait_until(application, lambda: bool(plans))
                )
                self.assertEqual(analyzer.calls, [])

                library.confirm_vision_indexing(plans[0], True)
                self.assertTrue(
                    _wait_until(
                        application,
                        lambda: bool(document_updates)
                        and getattr(document_updates[-1][0], "vision_page_count", 0)
                        == 1,
                    )
                )
                self.assertEqual(len(analyzer.calls), 1)
            finally:
                library.close()


class GeminiPageAnalyzerTests(unittest.TestCase):
    def test_uses_official_sdk_for_json_image_analysis_and_reports_usage(self) -> None:
        from google.genai import types

        response = Mock(
            text=(
                '{"pages":[{"slot":1,"headings":["Unit 1"],'
                '"extracted_text":"سلام","visual_description":"",'
                '"unreadable_content":[]}]}'
            ),
            usage_metadata=Mock(
                prompt_token_count=123,
                candidates_token_count=45,
            ),
        )
        client = Mock()
        client.models.generate_content.return_value = response
        with patch(
            "knowledge.vision._create_gemini_runtime",
            return_value=(client, types),
        ):
            analysis = GeminiPageAnalyzer().analyze(b"image bytes")

        self.assertEqual(analysis.headings, ("Unit 1",))
        self.assertEqual(analysis.extracted_text, "سلام")
        self.assertEqual(analysis.input_tokens, 123)
        self.assertEqual(analysis.output_tokens, 45)
        request = client.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], VISION_MODEL)
        self.assertEqual(request["contents"][0], VISION_PROMPT)
        self.assertEqual(request["contents"][1], "PAGE_SLOT: 1")
        self.assertIsInstance(request["contents"][2], types.Part)

    def test_surfaces_gemini_quota_and_network_errors(self) -> None:
        from google.genai import types

        client = Mock()
        client.models.generate_content.side_effect = RuntimeError("quota exceeded")
        with patch(
            "knowledge.vision._create_gemini_runtime",
            return_value=(client, types),
        ):
            with self.assertRaisesRegex(VisionAnalysisError, "quota exceeded"):
                GeminiPageAnalyzer().analyze(b"image bytes")

    def test_reads_page_cache_records_from_the_previous_format(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "old-course.pdf"
            cache = VisionPageCache(Path(temporary_directory) / "vision-cache")
            page_cache_path = cache._cache_path(path, 3, "old-image-hash")
            page_cache_path.parent.mkdir(parents=True)
            page_cache_path.write_text(
                json.dumps(
                    {
                        "headings": ["Legacy heading"],
                        "extracted_text": "Saved page text",
                        "visual_description": "",
                        "unreadable_content": [],
                        "input_tokens": 25,
                        "output_tokens": 10,
                    }
                ),
                encoding="utf-8",
            )

            cached = cache.get(path, 3, "old-image-hash")

            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.extracted_text, "Saved page text")
            self.assertEqual(cached.input_tokens, 25)


def _wait_until(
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


def _create_scanned_pdf(
    path: Path,
    page_count: int = 1,
    marked_pages: tuple[int, ...] = (),
) -> None:
    document = pymupdf.open()
    try:
        for page_number in range(1, page_count + 1):
            page = document.new_page()
            image = pymupdf.Pixmap(
                pymupdf.csRGB,
                pymupdf.IRect(0, 0, 20, 20),
                False,
            )
            image.clear_with(255)
            page.insert_image(page.rect, stream=image.tobytes("png"))
            if page_number in marked_pages:
                page.draw_rect(
                    pymupdf.Rect(20, 20, 80, 80),
                    color=(1, 0, 0),
                    fill=(1, 0, 0),
                )
        document.save(path)
    finally:
        document.close()


class _FakeVisionAnalyzer:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def analyze_batch(
        self,
        pages: Sequence[RenderedPdfPage],
    ) -> tuple[VisionPageAnalysis, ...]:
        self.calls.append(len(pages))
        return tuple(
            VisionPageAnalysis(
                headings=("Photosynthesis",),
                extracted_text="Chlorophyll captures light. کلروفیل نور را جذب می‌کند",
                visual_description="Table with cells.",
                unreadable_content=(),
                sections=("Light-dependent reactions",),
                summary="Photosynthesis converts light energy.",
                structured_info={"tables": [{"name": "cells"}]},
                input_tokens=100,
                output_tokens=50,
            )
            for _ in pages
        )


if __name__ == "__main__":
    unittest.main()
