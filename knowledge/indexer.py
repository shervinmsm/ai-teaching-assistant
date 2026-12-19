"""Index PDF pages into a persistent local SQLite cache."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Protocol

from diagnostics.performance import PerformanceDiagnostics
from knowledge.database import (
    DocumentDatabase,
    database_connection,
    initialize_database,
    utc_timestamp,
)
from knowledge.pdf_reader import PdfPage, PdfProcessingError, extract_pdf_pages
from knowledge.vision import (
    ESTIMATED_INPUT_TOKENS_PER_PAGE,
    ESTIMATED_OUTPUT_TOKENS_PER_PAGE,
    GeminiPageAnalyzer,
    RenderedPdfPage,
    VISION_BATCH_SIZE,
    VisionAnalysisError,
    VisionPageAnalysis,
    VisionPageCache,
    calculate_paid_tier_cost,
    estimate_page_cost,
    iter_rendered_pdf_pages,
)

CHUNK_CHARACTER_LIMIT = 1_000
CHUNK_OVERLAP_CHARACTERS = 120


@dataclass(frozen=True)
class DocumentInfo:
    """Display information and any OCR/indexing warning for a source PDF."""

    path: str
    name: str
    page_count: int
    chunk_count: int
    ocr_pages: tuple[int, ...] = ()
    error: str | None = None
    vision_page_count: int = 0


@dataclass(frozen=True)
class DocumentChunk:
    """A searchable passage with its exact source-page reference."""

    chunk_id: str
    document_path: str
    document_name: str
    page_number: int
    heading: str | None
    text: str


@dataclass(frozen=True)
class IndexSnapshot:
    """Indexed documents, searchable chunks, and cache information."""

    documents: tuple[DocumentInfo, ...]
    chunks: tuple[DocumentChunk, ...]
    indexed_count: int
    reused_count: int
    warnings: tuple[str, ...] = ()
    vision_analyzed_count: int = 0
    vision_reused_count: int = 0
    vision_input_tokens: int = 0
    vision_output_tokens: int = 0
    vision_cost_usd: float = 0.0
    vision_cost_is_estimated: bool = False


@dataclass(frozen=True)
class VisionPageReference:
    """A page that requires a new Gemini request after user confirmation."""

    document_path: str
    document_name: str
    page_number: int
    image_sha256: str


@dataclass(frozen=True)
class VisionIndexPlan:
    """Local-only preflight results for one document indexing run."""

    pdf_paths: tuple[str, ...]
    file_hashes: tuple[tuple[str, str], ...]
    uncached_pages: tuple[VisionPageReference, ...]
    cached_page_count: int
    estimated_cost_usd: float
    batch_count: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisionProgress:
    """Usage and progress after a page has been analyzed."""

    completed_pages: int
    total_pages: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    cost_is_estimated: bool
    batch_number: int
    batch_count: int


class _PageBatchAnalyzer(Protocol):
    def analyze_batch(
        self,
        pages: Sequence[RenderedPdfPage],
    ) -> tuple[VisionPageAnalysis, ...]: ...


class DocumentIndexer:
    """Detect changed pages, request approval, and persist indexed content."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        page_extractor: Callable[[str | Path], tuple[PdfPage, ...]] = extract_pdf_pages,
        vision_cache: VisionPageCache | None = None,
        vision_analyzer_factory: Callable[[], _PageBatchAnalyzer] = GeminiPageAnalyzer,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path else default_cache_path()
        self.database_path = self.cache_path
        self._database = DocumentDatabase(self.database_path)
        self._page_extractor = page_extractor
        self._legacy_vision_cache = vision_cache or VisionPageCache()
        self._vision_analyzer_factory = vision_analyzer_factory
        if diagnostics is not None and vision_analyzer_factory is GeminiPageAnalyzer:
            self._vision_analyzer_factory = lambda: GeminiPageAnalyzer(
                diagnostics=diagnostics
            )

    def prepare_vision_index(
        self,
        pdf_paths: Iterable[str | Path],
    ) -> VisionIndexPlan:
        """Find uncached scanned pages without contacting Gemini."""
        paths = [
            path
            for path in _normalize_paths(pdf_paths)
            if path.suffix.casefold() == ".pdf"
        ]
        path_hashes: list[tuple[str, str]] = []
        uncached_pages: list[VisionPageReference] = []
        cached_page_count = 0
        warnings: list[str] = []
        initialize_database(self.database_path)

        with database_connection(self.database_path) as connection:
            for path in paths:
                if path.suffix.casefold() != ".pdf":
                    continue
                cache_key = str(path)
                try:
                    file_hash = _sha256_file(path)
                    cached_document = self._database.get_document(connection, path)
                    if (
                        cached_document is not None
                        and cached_document["pdf_sha256"] == file_hash
                        and cached_document["status"] == "ready"
                    ):
                        cached_page_rows = self._database.get_pages(
                            connection,
                            int(cached_document["document_id"]),
                        )
                        if (
                            len(cached_page_rows) == cached_document["page_count"]
                            and all(
                                row["status"] == "ready"
                                for row in cached_page_rows.values()
                            )
                        ):
                            cached_page_count += sum(
                                row["source"] == "gemini"
                                for row in cached_page_rows.values()
                            )
                            path_hashes.append((cache_key, file_hash))
                            continue
                    pages = self._page_extractor(path)
                    rendered_pages = {
                        rendered.page_number: rendered
                        for rendered in iter_rendered_pdf_pages(
                            path,
                            {
                                page.page_number
                                for page in pages
                                if page.requires_ocr
                            },
                        )
                    }
                except (PdfProcessingError, OSError, ValueError) as error:
                    warnings.append(f"Could not inspect {path.name}: {error}")
                    continue
                path_hashes.append((cache_key, file_hash))
                document = self._database.get_document(connection, path)
                database_pages = (
                    self._database.get_pages(connection, int(document["document_id"]))
                    if document is not None
                    else {}
                )
                for page in pages:
                    if not page.requires_ocr:
                        continue
                    rendered = rendered_pages[page.page_number]
                    page_hash = _page_sha256(page, rendered.image_sha256)
                    cached = database_pages.get(page.page_number)
                    if (
                        cached is not None
                        and cached["page_sha256"] == page_hash
                        and cached["status"] == "ready"
                    ):
                        cached_page_count += 1
                        continue
                    legacy_analysis = self._legacy_vision_cache.get(
                        path,
                        page.page_number,
                        rendered.image_sha256,
                    )
                    if legacy_analysis is not None:
                        cached_page_count += 1
                        continue
                    uncached_pages.append(
                        VisionPageReference(
                            document_path=cache_key,
                            document_name=path.name,
                            page_number=page.page_number,
                            image_sha256=rendered.image_sha256,
                        )
                    )

        pages_per_document: dict[str, int] = {}
        for page in uncached_pages:
            pages_per_document[page.document_path] = (
                pages_per_document.get(page.document_path, 0) + 1
            )
        return VisionIndexPlan(
            pdf_paths=tuple(str(path) for path in paths),
            file_hashes=tuple(path_hashes),
            uncached_pages=tuple(uncached_pages),
            cached_page_count=cached_page_count,
            estimated_cost_usd=estimate_page_cost(len(uncached_pages)),
            batch_count=sum(
                (page_count + VISION_BATCH_SIZE - 1) // VISION_BATCH_SIZE
                for page_count in pages_per_document.values()
            ),
            warnings=tuple(warnings),
        )

    def index_documents(
        self,
        pdf_paths: Iterable[str | Path],
        *,
        vision_approved: bool = False,
        vision_plan: VisionIndexPlan | None = None,
        progress_callback: Callable[[VisionProgress], None] | None = None,
    ) -> IndexSnapshot:
        paths = [path for path in _normalize_paths(pdf_paths) if path.suffix.casefold() == ".pdf"]
        path_strings = tuple(str(path) for path in paths)
        if vision_plan is not None and path_strings != vision_plan.pdf_paths:
            raise PdfProcessingError(
                "The PDF list changed after the vision estimate. Refresh the index "
                "and confirm the updated estimate."
            )

        expected_hashes = dict(vision_plan.file_hashes) if vision_plan else {}
        for path in paths:
            expected_hash = expected_hashes.get(str(path))
            if expected_hash is not None and _sha256_file(path) != expected_hash:
                raise PdfProcessingError(
                    f"{path.name} changed after the vision estimate. Refresh the "
                    "index and confirm the updated estimate."
                )
        approved_pages = (
            {
                (page.document_path, page.page_number, page.image_sha256)
                for page in vision_plan.uncached_pages
            }
            if vision_plan is not None
            else None
        )

        initialize_database(self.database_path)
        documents: list[DocumentInfo] = []
        chunks: list[DocumentChunk] = []
        warnings = list(vision_plan.warnings) if vision_plan else []
        indexed_count = 0
        reused_count = 0
        vision_analyzed_count = 0
        vision_reused_count = 0
        vision_input_tokens = 0
        vision_output_tokens = 0
        vision_cost_usd = 0.0
        vision_cost_is_estimated = False
        vision_completed_pages = 0
        vision_batches_completed = 0
        vision_total_pages = len(vision_plan.uncached_pages) if vision_plan else 0
        vision_total_batches = vision_plan.batch_count if vision_plan else 0
        analyzer: _PageBatchAnalyzer | None = None

        with database_connection(self.database_path) as connection:
            self._database.delete_missing_documents(
                connection,
                tuple(str(path.resolve()) for path in paths),
            )
            connection.commit()
            for path in paths:
                cache_key = str(path)
                pending_batch: list[tuple[PdfPage, RenderedPdfPage]] = []
                current_page_hashes: dict[int, str] = {}
                try:
                    file_hash = _sha256_file(path)
                    old_document = self._database.get_document(connection, path)
                    if (
                        old_document is not None
                        and old_document["pdf_sha256"] == file_hash
                        and old_document["status"] == "ready"
                    ):
                        cached_rows = self._database.get_pages(
                            connection,
                            int(old_document["document_id"]),
                        )
                        if (
                            len(cached_rows) == old_document["page_count"]
                            and all(
                                row["status"] == "ready"
                                for row in cached_rows.values()
                            )
                        ):
                            cached_pages = tuple(
                                _page_from_database(
                                    PdfPage(
                                        page_number=int(row["page_number"]),
                                        text=str(row["pdf_text_layer"]),
                                        headings=tuple(
                                            json.loads(str(row["headings_json"]))
                                        ),
                                        requires_ocr=row["source"] == "gemini",
                                    ),
                                    row,
                                )
                                for row in (
                                    cached_rows[page_number]
                                    for page_number in sorted(cached_rows)
                                )
                            )
                            info, document_chunks = _index_pages(path, cached_pages)
                            documents.append(info)
                            chunks.extend(document_chunks)
                            reused_count += 1
                            vision_reused_count += sum(
                                row["source"] == "gemini"
                                for row in cached_rows.values()
                            )
                            continue
                    pages = self._page_extractor(path)
                    scanned_pages = {
                        page.page_number: page
                        for page in pages
                        if page.requires_ocr
                    }
                    rendered_pages = {
                        rendered.page_number: rendered
                        for rendered in iter_rendered_pdf_pages(
                            path,
                            set(scanned_pages),
                        )
                    }
                    old_pages = (
                        self._database.get_pages(
                            connection,
                            int(old_document["document_id"]),
                        )
                        if old_document is not None
                        else {}
                    )
                    active_document_id = self._database.begin_document(
                        connection,
                        path,
                        path.name,
                        file_hash,
                        len(pages),
                    )
                    self._database.delete_pages_after(
                        connection,
                        active_document_id,
                        len(pages),
                    )
                    connection.commit()

                    current_page_hashes = {
                        page.page_number: _page_sha256(
                            page,
                            rendered_pages[page.page_number].image_sha256
                            if page.requires_ocr
                            else "",
                        )
                        for page in pages
                    }
                    analysis_by_page: dict[int, VisionPageAnalysis] = {}
                    cached_page_numbers: set[int] = set()
                    page_results: list[PdfPage] = []

                    for page in pages:
                        page_hash = current_page_hashes[page.page_number]
                        cached = old_pages.get(page.page_number)
                        if (
                            cached is not None
                            and cached["page_sha256"] == page_hash
                            and cached["status"] == "ready"
                        ):
                            cached_page_numbers.add(page.page_number)
                            if cached["source"] == "gemini":
                                analysis_by_page[page.page_number] = (
                                    _analysis_from_database(cached)
                                )
                                vision_reused_count += 1
                            continue

                        if not page.requires_ocr:
                            continue
                        rendered = rendered_pages[page.page_number]
                        legacy_analysis = self._legacy_vision_cache.get(
                            path,
                            page.page_number,
                            rendered.image_sha256,
                        )
                        if legacy_analysis is not None:
                            analysis_by_page[page.page_number] = legacy_analysis
                            vision_reused_count += 1
                            continue

                        page_was_approved = vision_approved and (
                            approved_pages is None
                            or (
                                str(path),
                                page.page_number,
                                rendered.image_sha256,
                            )
                            in approved_pages
                        )
                        if page_was_approved:
                            pending_batch.append((page, rendered))
                        else:
                            self._store_page(
                                connection,
                                active_document_id,
                                page,
                                page_hash,
                                None,
                                "awaiting_approval",
                            )
                            page_results.append(page)

                    def analyze_pending_batch() -> None:
                        nonlocal analyzer
                        nonlocal vision_analyzed_count
                        nonlocal vision_input_tokens
                        nonlocal vision_output_tokens
                        nonlocal vision_cost_usd
                        nonlocal vision_cost_is_estimated
                        nonlocal vision_completed_pages
                        nonlocal vision_batches_completed
                        if not pending_batch:
                            return
                        if analyzer is None:
                            analyzer = self._vision_analyzer_factory()
                        results = analyzer.analyze_batch(
                            tuple(rendered for _, rendered in pending_batch)
                        )
                        if len(results) != len(pending_batch):
                            raise VisionAnalysisError(
                                "Gemini returned an incomplete page batch; no page "
                                "from that batch was cached."
                            )
                        for (source_page, _), analysis in zip(pending_batch, results):
                            analysis_by_page[source_page.page_number] = analysis
                            self._store_page(
                                connection,
                                active_document_id,
                                source_page,
                                current_page_hashes[source_page.page_number],
                                analysis,
                                "ready",
                            )
                            vision_analyzed_count += 1
                            input_count = analysis.input_tokens
                            output_count = analysis.output_tokens
                            if input_count is None or output_count is None:
                                vision_cost_is_estimated = True
                                input_count = ESTIMATED_INPUT_TOKENS_PER_PAGE
                                output_count = ESTIMATED_OUTPUT_TOKENS_PER_PAGE
                            vision_input_tokens += input_count
                            vision_output_tokens += output_count
                            vision_cost_usd += calculate_paid_tier_cost(
                                input_count,
                                output_count,
                            )
                        connection.commit()
                        vision_completed_pages += len(pending_batch)
                        vision_batches_completed += 1
                        if progress_callback is not None:
                            progress_callback(
                                VisionProgress(
                                    completed_pages=vision_completed_pages,
                                    total_pages=vision_total_pages,
                                    input_tokens=vision_input_tokens,
                                    output_tokens=vision_output_tokens,
                                    cost_usd=vision_cost_usd,
                                    cost_is_estimated=vision_cost_is_estimated,
                                    batch_number=vision_batches_completed,
                                    batch_count=vision_total_batches,
                                )
                            )
                        pending_batch.clear()

                    pending_pages = tuple(pending_batch)
                    pending_batch.clear()
                    for start in range(0, len(pending_pages), VISION_BATCH_SIZE):
                        pending_batch.extend(
                            pending_pages[start : start + VISION_BATCH_SIZE]
                        )
                        analyze_pending_batch()

                    for page in pages:
                        page_hash = current_page_hashes[page.page_number]
                        analysis = analysis_by_page.get(page.page_number)
                        cached = old_pages.get(page.page_number)
                        if page.page_number in cached_page_numbers and cached is not None:
                            page_results.append(_page_from_database(page, cached))
                            continue
                        if page.requires_ocr and analysis is None:
                            rendered = rendered_pages[page.page_number]
                            analysis = self._legacy_vision_cache.get(
                                path,
                                page.page_number,
                                rendered.image_sha256,
                            )
                        if analysis is not None:
                            self._store_page(
                                connection,
                                active_document_id,
                                page,
                                page_hash,
                                analysis,
                                "ready",
                            )
                            searchable_text = analysis.searchable_text()
                            page_results.append(
                                replace(
                                    page,
                                    text="\n".join(
                                        text
                                        for text in (
                                            page.text.strip(),
                                            "\n".join(analysis.headings),
                                            "\n".join(analysis.sections),
                                            searchable_text,
                                        )
                                        if text
                                    ),
                                    headings=tuple(
                                        dict.fromkeys(
                                            (*page.headings, *analysis.headings)
                                        )
                                    ),
                                    requires_ocr=bool(analysis.unreadable_content),
                                    vision_analyzed=True,
                                )
                            )
                        elif page.page_number not in {
                            result.page_number for result in page_results
                        }:
                            self._store_page(
                                connection,
                                active_document_id,
                                page,
                                page_hash,
                                None,
                                "ready" if not page.requires_ocr else "awaiting_approval",
                            )
                            page_results.append(page)

                    info, document_chunks = _index_pages(path, tuple(page_results))
                    indexed_page_rows = self._database.get_pages(
                        connection,
                        active_document_id,
                    )
                    has_unapproved_pages = any(
                        row["status"] == "awaiting_approval"
                        for row in indexed_page_rows.values()
                    )
                    self._database.finish_document(
                        connection,
                        active_document_id,
                        "awaiting_approval" if has_unapproved_pages else "ready",
                    )
                    connection.commit()
                    if old_document is not None and all(
                        old_pages.get(page.page_number, {}).get("page_sha256")
                        == current_page_hashes[page.page_number]
                        and old_pages.get(page.page_number, {}).get("status")
                        == "ready"
                        for page in pages
                    ):
                        reused_count += 1
                    else:
                        indexed_count += 1
                except (
                    PdfProcessingError,
                    VisionAnalysisError,
                    OSError,
                    ValueError,
                    RuntimeError,
                    sqlite3.Error,
                ) as error:
                    connection.rollback()
                    info = DocumentInfo(
                        path=cache_key,
                        name=path.name,
                        page_count=0,
                        chunk_count=0,
                        error=str(error),
                    )
                    document_chunks = ()
                    existing = self._database.get_document(connection, path)
                    if existing is not None:
                        failed_document_id = int(existing["document_id"])
                        for failed_page, _ in pending_batch:
                            page_hash = current_page_hashes.get(failed_page.page_number)
                            if page_hash is None:
                                continue
                            self._store_page(
                                connection,
                                failed_document_id,
                                failed_page,
                                page_hash,
                                None,
                                "error",
                            )
                        self._database.finish_document(
                            connection,
                            failed_document_id,
                            "error",
                            str(error),
                        )
                        connection.commit()
                documents.append(info)
                chunks.extend(document_chunks)
                if info.error:
                    warnings.append(f"{path.name}: {info.error}")

        return IndexSnapshot(
            documents=tuple(documents),
            chunks=tuple(chunks),
            indexed_count=indexed_count,
            reused_count=reused_count,
            warnings=tuple(warnings),
            vision_analyzed_count=vision_analyzed_count,
            vision_reused_count=vision_reused_count,
            vision_input_tokens=vision_input_tokens,
            vision_output_tokens=vision_output_tokens,
            vision_cost_usd=vision_cost_usd,
            vision_cost_is_estimated=vision_cost_is_estimated,
        )

    def _store_page(
        self,
        connection: sqlite3.Connection,
        document_id: int,
        page: PdfPage,
        page_hash: str,
        analysis: VisionPageAnalysis | None,
        status: str,
    ) -> None:
        now = utc_timestamp()
        self._database.upsert_page(
            connection,
            document_id=document_id,
            page_number=page.page_number,
            page_sha256=page_hash,
            pdf_text_layer=page.text,
            original_text=analysis.extracted_text if analysis else page.text,
            headings=tuple(dict.fromkeys((*page.headings, *(analysis.headings if analysis else ())))),
            sections=analysis.sections if analysis else (),
            visual_description=analysis.visual_description if analysis else "",
            ai_summary=analysis.summary if analysis else "",
            structured_info=analysis.structured_info if analysis else {},
            unreadable_content=analysis.unreadable_content if analysis else (),
            source="gemini" if analysis else "pdf",
            status=status,
            processing_started_at=now if status == "ready" else None,
            processed_at=now if status == "ready" else None,
            input_tokens=analysis.input_tokens if analysis else None,
            output_tokens=analysis.output_tokens if analysis else None,
        )


def default_cache_path() -> Path:
    """Return the requested SQLite cache location inside the project."""
    return Path(__file__).resolve().parents[1] / "data" / "document_cache.db"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_paths(pdf_paths: Iterable[str | Path]) -> list[Path]:
    return sorted(
        {Path(path).resolve() for path in pdf_paths},
        key=lambda path: path.name.casefold(),
    )


def _page_sha256(page: PdfPage, image_sha256: str) -> str:
    payload = json.dumps(
        {
            "text": page.text,
            "headings": page.headings,
            "requires_ocr": page.requires_ocr,
            "image_sha256": image_sha256,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _analysis_from_database(row: dict[str, object]) -> VisionPageAnalysis:
    return VisionPageAnalysis(
        headings=tuple(json.loads(str(row["headings_json"]))),
        extracted_text=str(row["original_text"]),
        visual_description=str(row["visual_description"]),
        unreadable_content=tuple(json.loads(str(row["unreadable_content_json"]))),
        sections=tuple(json.loads(str(row["sections_json"]))),
        summary=str(row["ai_summary"]),
        structured_info=json.loads(str(row["structured_info_json"])),
        input_tokens=_database_token_count(row["input_tokens"]),
        output_tokens=_database_token_count(row["output_tokens"]),
    )


def _database_token_count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value >= 0 else None
    return None


def _page_from_database(page: PdfPage, row: dict[str, object]) -> PdfPage:
    if row["source"] != "gemini":
        return page
    analysis = _analysis_from_database(row)
    return replace(
        page,
        text="\n".join(
            text
            for text in (
                page.text.strip(),
                "\n".join(analysis.headings),
                "\n".join(analysis.sections),
                analysis.searchable_text(),
            )
            if text
        ),
        headings=tuple(dict.fromkeys((*page.headings, *analysis.headings))),
        requires_ocr=bool(analysis.unreadable_content),
        vision_analyzed=True,
    )


def _index_pages(
    path: Path,
    pages: tuple[PdfPage, ...],
) -> tuple[DocumentInfo, tuple[DocumentChunk, ...]]:
    chunks: list[DocumentChunk] = []
    ocr_pages = tuple(page.page_number for page in pages if page.requires_ocr)
    current_heading: str | None = None
    for page in pages:
        if not page.text.strip():
            continue
        page_sections, current_heading = _split_page_sections(page, current_heading)
        chunk_number = 0
        for heading, section_text in page_sections:
            for text in _split_text(section_text):
                chunk_number += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{path.name}:{page.page_number}:{chunk_number}",
                        document_path=str(path.resolve()),
                        document_name=path.name,
                        page_number=page.page_number,
                        heading=heading,
                        text=text,
                    )
                )

    info = DocumentInfo(
        path=str(path.resolve()),
        name=path.name,
        page_count=len(pages),
        chunk_count=len(chunks),
        ocr_pages=ocr_pages,
        vision_page_count=sum(page.vision_analyzed for page in pages),
    )
    return info, tuple(chunks)


def _split_page_sections(
    page: PdfPage,
    previous_heading: str | None,
) -> tuple[tuple[tuple[str | None, str], ...], str | None]:
    heading_candidates = {
        re.sub(r"\s+", " ", heading).strip()
        for heading in page.headings
    }
    sections: list[tuple[str | None, str]] = []
    current_heading = previous_heading
    current_lines: list[str] = []

    def finish_section() -> None:
        section_text = "\n".join(current_lines).strip()
        if section_text:
            sections.append((current_heading, section_text))
        current_lines.clear()

    for line in page.text.splitlines():
        normalized_line = re.sub(r"\s+", " ", line).strip()
        if normalized_line in heading_candidates:
            finish_section()
            current_heading = normalized_line
        current_lines.append(line)
    finish_section()
    return tuple(sections), current_heading


def _split_text(
    text: str,
    max_characters: int = CHUNK_CHARACTER_LIMIT,
    overlap_characters: int = CHUNK_OVERLAP_CHARACTERS,
) -> tuple[str, ...]:
    paragraphs = [
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs or [text.strip()]:
        if len(paragraph) <= max_characters:
            if current and len(current) + len(paragraph) + 1 <= max_characters:
                current = f"{current} {paragraph}"
            else:
                if current:
                    chunks.append(current)
                current = paragraph
            continue

        if current:
            chunks.append(current)
            current = ""
        remaining = paragraph
        while len(remaining) > max_characters:
            split_at = remaining.rfind(" ", 0, max_characters + 1)
            if split_at <= 0:
                split_at = max_characters
            chunks.append(remaining[:split_at].strip())
            overlap_start = remaining.rfind(
                " ",
                0,
                max(0, split_at - overlap_characters) + 1,
            )
            next_start = overlap_start + 1 if overlap_start >= 0 else split_at
            remaining = remaining[next_start:].strip()
        current = remaining
    if current:
        chunks.append(current)
    return tuple(chunk for chunk in chunks if chunk)
