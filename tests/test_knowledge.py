from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from time import monotonic, sleep
import unittest
from unittest.mock import Mock

import pymupdf
from PySide6.QtWidgets import QApplication

from audio.transcription import TranscriptSegment
from knowledge.indexer import DocumentChunk, DocumentIndexer, DocumentInfo
from knowledge.manager import DocumentLibrary
from knowledge.pdf_reader import extract_pdf_pages
from knowledge.search import LocalDocumentSearch, tokenize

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


if __name__ == "__main__":
    unittest.main()
