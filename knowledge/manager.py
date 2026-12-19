"""Background document import, indexing, search, and library management."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import filecmp
from pathlib import Path
import shutil
from threading import Event, Lock
from time import monotonic
from typing import Callable, TypeVar

from PySide6.QtCore import QObject, Signal

from diagnostics.performance import PerformanceDiagnostics
from knowledge.indexer import (
    DocumentChunk,
    DocumentIndexer,
    IndexSnapshot,
    VisionIndexPlan,
    VisionProgress,
)
from knowledge.search import LocalDocumentSearch, SQLiteDocumentSearch, SearchMatch

T = TypeVar("T")
MAX_SEARCH_QUERY_CHARACTERS = 4_000


class DocumentLibrary(QObject):
    """Keep document I/O and local search off the interface thread."""

    documents_changed = Signal(object)
    matches_changed = Signal(object)
    status_changed = Signal(str)
    progress_changed = Signal(object)
    error_occurred = Signal(str)
    vision_confirmation_requested = Signal(object)
    vision_confirmation_pending = Signal(bool)

    def __init__(
        self,
        documents_directory: str | Path,
        indexer: DocumentIndexer | None = None,
        search_engine: LocalDocumentSearch | SQLiteDocumentSearch | None = None,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        super().__init__()
        self.documents_directory = Path(documents_directory).resolve()
        self.documents_directory.mkdir(parents=True, exist_ok=True)
        self._indexer = indexer or DocumentIndexer(diagnostics=diagnostics)
        self._search_engine = search_engine or SQLiteDocumentSearch(
            self._indexer.database_path
        )
        self._diagnostics = diagnostics
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ClassroomAI-Documents",
        )
        self._search_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ClassroomAI-DocumentSearch",
        )
        self._state_lock = Lock()
        self._chunks: tuple[DocumentChunk, ...] = ()
        self._matches: tuple[SearchMatch, ...] = ()
        self._search_generation = 0
        self._closed = Event()
        self._pending_plan_lock = Lock()
        self._pending_plan: VisionIndexPlan | None = None

    def get_relevant_passages(self) -> tuple[SearchMatch, ...]:
        """Return the latest retrieved passages for future assistant components."""
        with self._state_lock:
            return self._matches

    def search_for_assistant(
        self,
        query: str,
        limit: int = 5,
    ) -> tuple[SearchMatch, ...]:
        """Search locally; callers should run this from a background worker."""
        with self._state_lock:
            chunks = self._chunks
        started = monotonic()
        try:
            return self._search_engine.search(query, chunks, limit)
        finally:
            if self._diagnostics is not None:
                self._diagnostics.record_document_search(
                    (monotonic() - started) * 1_000
                )

    def scan_documents(self) -> None:
        """Check the library and request consent before sending scanned pages."""
        with self._pending_plan_lock:
            if self._pending_plan is not None:
                self._emit_status("Waiting for confirmation to analyze PDF pages.")
                return
        self._emit_status("Checking course PDFs...")
        self._submit(self._index_directory)

    def confirm_vision_indexing(
        self,
        plan: object,
        approved: bool,
    ) -> None:
        """Continue a preflighted indexing run after the UI asks for consent."""
        with self._pending_plan_lock:
            pending_plan = self._pending_plan
            if pending_plan is None or plan is not pending_plan:
                self._emit(
                    self.error_occurred.emit,
                    "The PDF indexing confirmation is no longer current. Refresh the index.",
                )
                return
            self._pending_plan = None
        self._emit(self.vision_confirmation_pending.emit, False)
        if approved:
            self._emit_status("Analyzing confirmed PDF pages with Gemini...")
        else:
            self._emit_status("Gemini page analysis cancelled; using local text only.")
        self._submit(lambda: self._run_index_plan(pending_plan, approved))

    def add_pdfs(self, source_paths: tuple[str, ...] | list[str]) -> None:
        """Copy selected PDFs into the library and index them in the background."""
        self._emit_status("Adding and indexing selected PDFs...")
        self._submit(lambda: self._add_pdfs(source_paths))

    def remove_pdf(self, document_path: str) -> None:
        """Remove one explicitly selected library PDF and refresh the index."""
        self._emit_status("Removing the selected PDF...")
        self._submit(lambda: self._remove_pdf(document_path))

    def search(self, query: str, limit: int = 5) -> None:
        """Search the current local index for a lecture transcript query."""
        normalized_query = query.strip()[:MAX_SEARCH_QUERY_CHARACTERS]
        with self._state_lock:
            self._search_generation += 1
            generation = self._search_generation
        if not normalized_query:
            self._emit(self.matches_changed.emit, ())
            return
        self._submit_search(
            lambda: self._search(normalized_query, limit, generation)
        )

    def close(self) -> None:
        """Stop accepting tasks without blocking the GUI on active PDF I/O."""
        self._closed.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._search_executor.shutdown(wait=False, cancel_futures=True)

    def _index_directory(self) -> None:
        pdf_paths = tuple(
            path
            for path in self.documents_directory.iterdir()
            if path.is_file() and path.suffix.casefold() == ".pdf"
        )
        plan = self._indexer.prepare_vision_index(pdf_paths)
        if plan.uncached_pages:
            with self._pending_plan_lock:
                self._pending_plan = plan
            self._emit(self.vision_confirmation_pending.emit, True)
            self._emit_status(
                f"Waiting for your approval to analyze "
                f"{len(plan.uncached_pages)} uncached page(s) with Gemini."
            )
            self._emit(self.vision_confirmation_requested.emit, plan)
            return
        self._apply_snapshot(
            self._indexer.index_documents(
                pdf_paths,
                vision_plan=plan,
                progress_callback=self._vision_progress,
            )
        )

    def _run_index_plan(
        self,
        plan: VisionIndexPlan,
        approved: bool,
    ) -> None:
        self._apply_snapshot(
            self._indexer.index_documents(
                plan.pdf_paths,
                vision_approved=approved,
                vision_plan=plan,
                progress_callback=self._vision_progress,
            )
        )

    def _vision_progress(self, progress: VisionProgress) -> None:
        self._emit(self.progress_changed.emit, progress)
        cost_label = (
            "estimated paid-tier cost"
            if progress.cost_is_estimated
            else "paid-tier cost estimate"
        )
        self._emit_status(
            f"Gemini vision: {progress.completed_pages}/"
            f"{progress.total_pages} page(s) analyzed · batch "
            f"{progress.batch_number}/{progress.batch_count} · {cost_label} "
            f"${progress.cost_usd:.4f}"
        )

    def _add_pdfs(self, source_paths: tuple[str, ...] | list[str]) -> None:
        added = 0
        issues: list[str] = []
        for source_text in source_paths:
            source = Path(source_text).expanduser().resolve()
            if source.suffix.casefold() != ".pdf":
                issues.append(f"{source.name} is not a PDF file.")
                continue
            if not source.is_file():
                issues.append(f"{source.name} no longer exists.")
                continue
            try:
                if source.parent == self.documents_directory:
                    added += 1
                    continue
                existing_documents = (
                    path
                    for path in self.documents_directory.iterdir()
                    if path.is_file() and path.suffix.casefold() == ".pdf"
                )
                if any(
                    filecmp.cmp(source, existing, shallow=False)
                    for existing in existing_documents
                    if existing != source and existing.is_file()
                ):
                    added += 1
                    continue
                destination = self._unique_destination(source.name)
                temporary_destination = destination.with_name(
                    f".{destination.name}.copying"
                )
                try:
                    shutil.copy2(source, temporary_destination)
                    temporary_destination.replace(destination)
                finally:
                    if temporary_destination.exists():
                        temporary_destination.unlink()
                added += 1
            except OSError as error:
                issues.append(f"Could not add {source.name}: {error}")

        self._index_directory()
        if issues:
            self._emit(self.error_occurred.emit, "\n".join(issues))
        elif added == 0:
            self._emit(self.error_occurred.emit, "No PDFs were added.")

    def _unique_destination(self, filename: str) -> Path:
        source_name = Path(filename)
        destination = self.documents_directory / source_name.name
        suffix_number = 2
        while destination.exists():
            destination = self.documents_directory / (
                f"{source_name.stem} ({suffix_number}){source_name.suffix}"
            )
            suffix_number += 1
        return destination

    def _remove_pdf(self, document_path: str) -> None:
        selected_path = Path(document_path).resolve()
        if (
            selected_path.parent != self.documents_directory
            or selected_path.suffix.casefold() != ".pdf"
        ):
            self._emit(
                self.error_occurred.emit,
                "Only a PDF inside the ClassroomAI documents folder can be removed.",
            )
            return
        if not selected_path.is_file():
            self._emit(self.error_occurred.emit, "The selected PDF no longer exists.")
            return
        try:
            selected_path.unlink()
        except OSError as error:
            self._emit(
                self.error_occurred.emit,
                f"Could not remove {selected_path.name}: {error}",
            )
            return
        self._index_directory()

    def _apply_snapshot(self, snapshot: IndexSnapshot) -> None:
        with self._state_lock:
            self._chunks = (
                snapshot.chunks
                if isinstance(self._search_engine, LocalDocumentSearch)
                else ()
            )
            self._matches = ()
        self._emit(self.documents_changed.emit, snapshot.documents)
        self._emit(self.matches_changed.emit, ())
        self._emit(
            self.status_changed.emit,
            _snapshot_status(snapshot),
        )
        if snapshot.warnings:
            self._emit(self.error_occurred.emit, "\n".join(snapshot.warnings))

    def _search(self, query: str, limit: int, generation: int) -> None:
        with self._state_lock:
            chunks = self._chunks
        started = monotonic()
        try:
            matches = self._search_engine.search(query, chunks, limit)
        finally:
            if self._diagnostics is not None:
                self._diagnostics.record_document_search(
                    (monotonic() - started) * 1_000
                )
        with self._state_lock:
            is_latest_search = generation == self._search_generation
            if is_latest_search:
                self._matches = matches
        if not is_latest_search and self._diagnostics is not None:
            self._diagnostics.increment("stale_search_results_discarded")
        if is_latest_search:
            self._emit(self.matches_changed.emit, matches)

    def _submit(self, operation: Callable[[], T]) -> None:
        if self._closed.is_set():
            self._emit(self.error_occurred.emit, "Document service is closed.")
            return
        if self._diagnostics is not None:
            self._diagnostics.task_delta("document_operation", 1)
        try:
            future = self._executor.submit(operation)
        except RuntimeError:
            if self._diagnostics is not None:
                self._diagnostics.task_delta("document_operation", -1)
            raise
        future.add_done_callback(self._complete_document_operation)

    def _submit_search(self, operation: Callable[[], T]) -> None:
        if self._closed.is_set():
            self._emit(self.error_occurred.emit, "Document service is closed.")
            return
        if self._diagnostics is not None:
            self._diagnostics.task_delta("document_search", 1)
        try:
            future = self._search_executor.submit(operation)
        except RuntimeError:
            if self._diagnostics is not None:
                self._diagnostics.task_delta("document_search", -1)
            raise
        future.add_done_callback(self._complete_search)

    def _complete_document_operation(self, future: Future[T]) -> None:
        if self._diagnostics is not None:
            self._diagnostics.task_delta("document_operation", -1)
        self._handle_future(future)

    def _complete_search(self, future: Future[T]) -> None:
        if self._diagnostics is not None:
            self._diagnostics.task_delta("document_search", -1)
        self._handle_future(future)

    def _handle_future(self, future: Future[T]) -> None:
        if self._closed.is_set():
            return
        try:
            future.result()
        except Exception as error:
            self._emit(
                self.error_occurred.emit,
                f"Document operation failed: {type(error).__name__}: {error}",
            )
            self._emit(self.status_changed.emit, "Document operation failed.")

    def _emit_status(self, message: str) -> None:
        self._emit(self.status_changed.emit, message)

    def _emit(
        self,
        emit_signal: Callable[..., None],
        *arguments: object,
    ) -> None:
        if not self._closed.is_set():
            emit_signal(*arguments)


def _snapshot_status(snapshot: IndexSnapshot) -> str:
    document_count = len(snapshot.documents)
    passage_count = len(snapshot.chunks)
    status = (
        f"{document_count} PDF(s) found · {passage_count} searchable passage(s) · "
        f"{snapshot.indexed_count} indexed · {snapshot.reused_count} reused"
    )
    ocr_pages = [
        f"{document.name}: pages {', '.join(map(str, document.ocr_pages))}"
        for document in snapshot.documents
        if document.ocr_pages
    ]
    if ocr_pages:
        status += " · OCR required: " + "; ".join(ocr_pages)
    if snapshot.vision_analyzed_count or snapshot.vision_reused_count:
        status += (
            f" · Gemini vision: {snapshot.vision_analyzed_count} analyzed, "
            f"{snapshot.vision_reused_count} page cache hit(s)"
        )
        if snapshot.vision_analyzed_count:
            cost_label = (
                "estimated paid-tier cost"
                if snapshot.vision_cost_is_estimated
                else "paid-tier cost estimate"
            )
            status += (
                f", {cost_label} ${snapshot.vision_cost_usd:.4f}"
                f" ({snapshot.vision_input_tokens} input / "
                f"{snapshot.vision_output_tokens} output tokens)"
            )
    failed_documents = [
        document.name for document in snapshot.documents if document.error
    ]
    if failed_documents:
        status += " · Could not read: " + ", ".join(failed_documents)
    return status
