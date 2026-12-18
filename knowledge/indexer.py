"""Chunk PDF pages and persist a local, content-hash-based search index."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Protocol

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
INDEX_VERSION = 3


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
    """Create and reuse a local JSON cache keyed by each PDF's SHA-256."""

    def __init__(
        self,
        cache_path: str | Path | None = None,
        page_extractor: Callable[[str | Path], tuple[PdfPage, ...]] = extract_pdf_pages,
        vision_cache: VisionPageCache | None = None,
        vision_analyzer_factory: Callable[[], _PageBatchAnalyzer] = GeminiPageAnalyzer,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path else default_cache_path()
        self._page_extractor = page_extractor
        self._vision_cache = vision_cache or VisionPageCache()
        self._vision_analyzer_factory = vision_analyzer_factory

    def prepare_vision_index(
        self,
        pdf_paths: Iterable[str | Path],
    ) -> VisionIndexPlan:
        """Find uncached scanned pages without contacting Gemini."""
        cache, cache_warning = self._load_cache()
        paths = _normalize_paths(pdf_paths)
        path_hashes: list[tuple[str, str]] = []
        uncached_pages: list[VisionPageReference] = []
        cached_page_count = 0
        warnings = [cache_warning] if cache_warning else []

        for path in paths:
            cache_key = str(path)
            try:
                file_hash = _sha256_file(path)
            except OSError as error:
                warnings.append(f"Could not read {path.name}: {error}")
                continue
            path_hashes.append((cache_key, file_hash))

            cached_entry = cache.get(cache_key)
            if (
                cached_entry is not None
                and cached_entry.get("sha256") == file_hash
                and cached_entry.get("version") == INDEX_VERSION
            ):
                continue

            try:
                pages = self._page_extractor(path)
                scanned_pages = {
                    page.page_number for page in pages if page.requires_ocr
                }
                for rendered_page in iter_rendered_pdf_pages(path, scanned_pages):
                    cached_analysis = self._vision_cache.get(
                        path,
                        rendered_page.page_number,
                        rendered_page.image_sha256,
                    )
                    if cached_analysis is not None:
                        cached_page_count += 1
                        continue
                    uncached_pages.append(
                        VisionPageReference(
                            document_path=cache_key,
                            document_name=path.name,
                            page_number=rendered_page.page_number,
                            image_sha256=rendered_page.image_sha256,
                        )
                    )
            except (PdfProcessingError, VisionAnalysisError, OSError, ValueError) as error:
                warnings.append(str(error))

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
        cache, cache_warning = self._load_cache()
        updated_cache: dict[str, dict[str, object]] = {}
        documents: list[DocumentInfo] = []
        chunks: list[DocumentChunk] = []
        indexed_count = 0
        reused_count = 0
        warnings: list[str] = []
        vision_analyzed_count = 0
        vision_reused_count = 0
        vision_input_tokens = 0
        vision_output_tokens = 0
        vision_cost_usd = 0.0
        vision_cost_is_estimated = False
        vision_completed_pages = 0
        vision_batches_completed = 0
        vision_total_pages = (
            len(vision_plan.uncached_pages) if vision_plan is not None else 0
        )
        vision_total_batches = (
            vision_plan.batch_count if vision_plan is not None else 0
        )
        if cache_warning:
            warnings.append(cache_warning)
        if vision_plan is not None:
            warnings.extend(vision_plan.warnings)

        paths = _normalize_paths(pdf_paths)
        expected_hashes = (
            dict(vision_plan.file_hashes) if vision_plan is not None else {}
        )
        if vision_plan is not None and tuple(str(path) for path in paths) != (
            vision_plan.pdf_paths
        ):
            raise PdfProcessingError(
                "The PDF list changed after the vision estimate. Refresh the index "
                "and confirm the updated estimate."
            )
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
        analyzer: _PageBatchAnalyzer | None = None
        for path in paths:
            if path.suffix.casefold() != ".pdf":
                continue
            cache_key = str(path)
            try:
                file_hash = _sha256_file(path)
            except OSError as error:
                info = DocumentInfo(
                    path=cache_key,
                    name=path.name,
                    page_count=0,
                    chunk_count=0,
                    error=f"Could not read {path.name}: {error}",
                )
                documents.append(info)
                warnings.append(info.error or f"Could not read {path.name}.")
                continue

            cached_entry = cache.get(cache_key)
            if (
                cached_entry is not None
                and cached_entry.get("sha256") == file_hash
                and cached_entry.get("version") == INDEX_VERSION
            ):
                try:
                    info, cached_chunks = _deserialize_entry(cached_entry)
                except (KeyError, TypeError, ValueError) as error:
                    warnings.append(
                        f"Rebuilding the cached index for {path.name}: {error}"
                    )
                else:
                    documents.append(info)
                    chunks.extend(cached_chunks)
                    updated_cache[cache_key] = cached_entry
                    reused_count += 1
                    if info.error:
                        warnings.append(info.error)
                    continue

            indexed_count += 1
            try:
                pages = self._page_extractor(path)
                scanned_pages = {
                    page.page_number: page
                    for page in pages
                    if page.requires_ocr
                }
                page_analyses: dict[int, VisionPageAnalysis] = {}
                pending_batch: list[tuple[PdfPage, RenderedPdfPage]] = []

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
                    batch_results = analyzer.analyze_batch(
                        tuple(rendered for _, rendered in pending_batch)
                    )
                    if len(batch_results) != len(pending_batch):
                        raise VisionAnalysisError(
                            "Gemini returned an incomplete page batch; no page "
                            "from that batch was cached."
                        )
                    for (scanned_page, rendered_page), analysis in zip(
                        pending_batch,
                        batch_results,
                    ):
                        self._vision_cache.save(
                            path,
                            scanned_page.page_number,
                            rendered_page.image_sha256,
                            analysis,
                        )
                        page_analyses[scanned_page.page_number] = analysis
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

                if scanned_pages:
                    for rendered_page in iter_rendered_pdf_pages(
                        path,
                        set(scanned_pages),
                    ):
                        scanned_page = scanned_pages[rendered_page.page_number]
                        page_analysis = self._vision_cache.get(
                            path,
                            scanned_page.page_number,
                            rendered_page.image_sha256,
                        )
                        if page_analysis is not None:
                            page_analyses[scanned_page.page_number] = page_analysis
                            vision_reused_count += 1
                            continue
                        if not vision_approved or (
                            approved_pages is not None
                            and (
                                str(path),
                                scanned_page.page_number,
                                rendered_page.image_sha256,
                            )
                            not in approved_pages
                        ):
                            continue
                        pending_batch.append((scanned_page, rendered_page))
                        if len(pending_batch) >= VISION_BATCH_SIZE:
                            analyze_pending_batch()
                    analyze_pending_batch()

                analyzed_pages: list[PdfPage] = []
                for page in pages:
                    page_analysis = (
                        page_analyses.get(page.page_number)
                        if page.requires_ocr
                        else None
                    )
                    if page_analysis is None:
                        analyzed_pages.append(page)
                        continue

                    searchable_text = page_analysis.searchable_text()
                    if not searchable_text and not page_analysis.headings:
                        analyzed_pages.append(
                            replace(page, vision_analyzed=True)
                        )
                        continue

                    page_text = "\n".join(
                        part
                        for part in (
                            page.text.strip(),
                            "\n".join(page_analysis.headings),
                            searchable_text,
                        )
                        if part
                    )
                    page_headings = tuple(
                        dict.fromkeys((*page.headings, *page_analysis.headings))
                    )
                    analyzed_pages.append(
                        replace(
                            page,
                            text=page_text,
                            headings=page_headings,
                            requires_ocr=bool(page_analysis.unreadable_content),
                            vision_analyzed=True,
                        )
                    )

                info, document_chunks = _index_pages(path, tuple(analyzed_pages))
            except (
                PdfProcessingError,
                VisionAnalysisError,
                OSError,
                ValueError,
                RuntimeError,
                StopIteration,
            ) as error:
                info = DocumentInfo(
                    path=cache_key,
                    name=path.name,
                    page_count=0,
                    chunk_count=0,
                    error=str(error),
                )
                document_chunks = ()

            documents.append(info)
            chunks.extend(document_chunks)
            if info.error:
                warnings.append(info.error)
            has_all_page_analyses = not info.error and all(
                not page.requires_ocr or page.vision_analyzed
                for page in analyzed_pages
            )
            if has_all_page_analyses:
                updated_cache[cache_key] = _serialize_entry(
                    file_hash,
                    info,
                    document_chunks,
                    tuple(analyzed_pages),
                )

        try:
            self._write_cache(updated_cache)
        except OSError as error:
            warnings.append(f"Could not save the local document index: {error}")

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

    def _load_cache(self) -> tuple[dict[str, dict[str, object]], str | None]:
        if not self.cache_path.exists():
            return {}, None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("version") != INDEX_VERSION or not isinstance(
                data.get("documents"), dict
            ):
                return {}, "The saved document index has an unsupported format and will be rebuilt."
            entries = data["documents"]
            return (
                {
                    key: value
                    for key, value in entries.items()
                    if isinstance(key, str) and isinstance(value, dict)
                },
                None,
            )
        except (OSError, json.JSONDecodeError, AttributeError) as error:
            return {}, f"The saved document index could not be read and will be rebuilt: {error}"

    def _write_cache(self, documents: dict[str, dict[str, object]]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": INDEX_VERSION, "documents": documents}
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_path.parent,
                prefix=f"{self.cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(data, temporary_file, ensure_ascii=False)
            temporary_path.replace(self.cache_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


def default_cache_path() -> Path:
    """Return a per-user cache path outside the project/repository."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ClassroomAI" / "document_index.json"
    return Path.home() / ".classroomai" / "document_index.json"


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


def _serialize_entry(
    file_hash: str,
    info: DocumentInfo,
    chunks: tuple[DocumentChunk, ...],
    pages: tuple[PdfPage, ...],
) -> dict[str, object]:
    return {
        "version": INDEX_VERSION,
        "sha256": file_hash,
        "document_name": info.name,
        "pages": [
            {
                "page_number": page.page_number,
                "text": page.text,
                "headings": list(page.headings),
                "vision_analyzed": page.vision_analyzed,
                "requires_ocr": page.requires_ocr,
            }
            for page in pages
        ],
        "info": {
            **asdict(info),
            "ocr_pages": list(info.ocr_pages),
        },
        "chunks": [asdict(chunk) for chunk in chunks],
    }


def _deserialize_entry(
    entry: dict[str, object],
) -> tuple[DocumentInfo, tuple[DocumentChunk, ...]]:
    info_data = entry["info"]
    chunks_data = entry["chunks"]
    if not isinstance(info_data, dict) or not isinstance(chunks_data, list):
        raise ValueError("the cached document entry is incomplete")

    info = DocumentInfo(
        path=str(info_data["path"]),
        name=str(info_data["name"]),
        page_count=int(info_data["page_count"]),
        chunk_count=int(info_data["chunk_count"]),
        ocr_pages=tuple(int(page) for page in info_data.get("ocr_pages", [])),
        error=(
            str(info_data["error"])
            if info_data.get("error") is not None
            else None
        ),
        vision_page_count=int(info_data.get("vision_page_count", 0)),
    )
    chunks: list[DocumentChunk] = []
    for chunk_data in chunks_data:
        if not isinstance(chunk_data, dict):
            raise ValueError("a cached passage is invalid")
        chunks.append(
            DocumentChunk(
                chunk_id=str(chunk_data["chunk_id"]),
                document_path=str(chunk_data["document_path"]),
                document_name=str(chunk_data["document_name"]),
                page_number=int(chunk_data["page_number"]),
                heading=(
                    str(chunk_data["heading"])
                    if chunk_data.get("heading") is not None
                    else None
                ),
                text=str(chunk_data["text"]),
            )
        )
    if info.chunk_count != len(chunks):
        raise ValueError("cached passage count does not match the document metadata")
    return info, tuple(chunks)
