"""Render PDF pages and analyze scanned content with Gemini vision."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any, Iterator, Sequence

import pymupdf

from diagnostics.performance import PerformanceDiagnostics
from networking.gemini_proxy import create_gemini_client

VISION_MODEL = "gemini-3.1-flash-lite"
VISION_PROMPT_VERSION = 1
PDF_RENDER_SCALE = 2.0
PDF_JPEG_QUALITY = 92
VISION_BATCH_SIZE = 5
MAX_OUTPUT_TOKENS = 12_000
INPUT_PRICE_PER_MILLION_TOKENS = 0.25
OUTPUT_PRICE_PER_MILLION_TOKENS = 1.50
ESTIMATED_INPUT_TOKENS_PER_PAGE = 2_300
ESTIMATED_OUTPUT_TOKENS_PER_PAGE = 1_500

VISION_PROMPT = """Analyze each scanned course-book page image following this
prompt. Read visible English and Persian (Farsi) text, headings, handwritten
notes, tables, equations, diagrams, and illustrations. Transcribe visible text
as faithfully as possible in recognized_text. Keep that field as transcription,
not a summary. Put AI-generated short summary and visual interpretation in
separate fields. Extract visible section headings and meaningful structured
table/equation/diagram information where legible. Do not infer missing content
or guess at illegible words. Put unclear content in unreadable_content and
explain what is unclear.

The request contains one or more images, each preceded by a PAGE_SLOT label.
Return exactly one result per input image, in the same order, with the matching
slot number. Return only this JSON structure:
{
  "pages": [
    {
      "slot": 1,
      "recognized_text": "visible printed and handwritten text, preserving useful order",
      "headings": ["visible section or unit headings"],
      "sections": ["section title or short visible section label"],
      "visual_description": "concise description of diagrams, tables, equations, or illustrations",
      "summary": "short AI-generated summary separate from the transcription",
      "structured_info": {"tables": [], "equations": [], "diagrams": []},
      "unreadable_content": ["specific text or visual details that cannot be read reliably"]
    }
  ]
}
Use empty strings or arrays when a field is not applicable. Do not return or
guess a document name or source page number; ClassroomAI attaches the exact PDF
filename and page number from the source."""


@dataclass(frozen=True)
class RenderedPdfPage:
    """A rendered page and its content digest for page-level cache matching."""

    page_number: int
    image_bytes: bytes
    image_sha256: str


@dataclass(frozen=True)
class VisionPageAnalysis:
    """Page content returned by Gemini, plus reported token usage when available."""

    headings: tuple[str, ...]
    extracted_text: str
    visual_description: str
    unreadable_content: tuple[str, ...]
    sections: tuple[str, ...] = ()
    summary: str = ""
    structured_info: dict[str, object] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None

    def searchable_text(self) -> str:
        searchable_sections = [
            self.extracted_text.strip(),
            self.visual_description.strip(),
            self.summary.strip(),
            json.dumps(self.structured_info, ensure_ascii=False),
        ]
        searchable_sections.extend(
            f"Unclear or unreadable: {item.strip()}"
            for item in self.unreadable_content
            if item.strip()
        )
        return "\n".join(section for section in searchable_sections if section)


class VisionPageCache:
    """Read page analyses written by the previous JSON-cache implementation."""

    def __init__(self, cache_directory: str | Path | None = None) -> None:
        self.cache_directory = (
            Path(cache_directory) if cache_directory else default_cache_directory()
        )

    def get(
        self,
        document_path: str | Path,
        page_number: int,
        image_sha256: str,
    ) -> VisionPageAnalysis | None:
        cache_path = self._cache_path(document_path, page_number, image_sha256)
        if not cache_path.exists():
            return None
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "analysis" in data:
                if (
                    data.get("document_name") != Path(document_path).name
                    or data.get("page_number") != page_number
                    or data.get("image_sha256") != image_sha256
                    or data.get("model") != VISION_MODEL
                    or data.get("prompt_version") != VISION_PROMPT_VERSION
                ):
                    return None
                return _deserialize_analysis(data["analysis"])
            return _deserialize_analysis(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _cache_path(
        self,
        document_path: str | Path,
        page_number: int,
        image_sha256: str,
    ) -> Path:
        identity = "|".join(
            (
                str(Path(document_path).resolve()),
                str(page_number),
                image_sha256,
                VISION_MODEL,
                str(VISION_PROMPT_VERSION),
                str(PDF_RENDER_SCALE),
                str(PDF_JPEG_QUALITY),
            )
        )
        name = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.cache_directory / f"{name}.json"


class VisionAnalysisError(RuntimeError):
    """Gemini could not analyze a PDF page."""


class GeminiPageAnalyzer:
    """Analyze small page batches using Google's official Gemini SDK."""

    def __init__(
        self,
        diagnostics: PerformanceDiagnostics | None = None,
    ) -> None:
        self._client: Any | None = None
        self._types: Any | None = None
        self._diagnostics = diagnostics

    def analyze(self, image_bytes: bytes) -> VisionPageAnalysis:
        page = RenderedPdfPage(page_number=1, image_bytes=image_bytes, image_sha256="")
        return self.analyze_batch((page,))[0]

    def analyze_batch(
        self,
        pages: Sequence[RenderedPdfPage],
    ) -> tuple[VisionPageAnalysis, ...]:
        if not pages:
            return ()
        if len(pages) > VISION_BATCH_SIZE:
            raise VisionAnalysisError(
                f"Gemini vision batches are limited to {VISION_BATCH_SIZE} pages."
            )

        contents: list[Any] = [VISION_PROMPT]
        for slot in range(1, len(pages) + 1):
            contents.extend(
                (
                    f"PAGE_SLOT: {slot}",
                    None,
                )
            )
        try:
            client = self._client
            types = self._types
            if client is None or types is None:
                client, types = _create_gemini_runtime()
                self._client = client
                self._types = types

            for slot, page in enumerate(pages, start=1):
                contents[2 * slot] = types.Part.from_bytes(
                    data=page.image_bytes,
                    mime_type="image/jpeg",
                )
            request_started = monotonic()
            try:
                response = client.models.generate_content(
                    model=VISION_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        max_output_tokens=MAX_OUTPUT_TOKENS,
                        temperature=0,
                    ),
                )
            finally:
                if self._diagnostics is not None:
                    self._diagnostics.record_gemini_request(
                        (monotonic() - request_started) * 1_000,
                        operation="vision",
                    )
        except Exception as error:
            raise VisionAnalysisError(
                f"Gemini vision request failed: {type(error).__name__}: {error}"
            ) from error
        response_text = getattr(response, "text", None)
        if not isinstance(response_text, str) or not response_text.strip():
            raise VisionAnalysisError("Gemini returned an empty vision analysis.")
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError as error:
            raise VisionAnalysisError(
                f"Gemini returned invalid JSON for a PDF page: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise VisionAnalysisError("Gemini returned an invalid PDF batch analysis.")
        page_results = payload.get("pages")
        if not isinstance(page_results, list) or len(page_results) != len(pages):
            raise VisionAnalysisError(
                "Gemini returned an incomplete PDF page batch; no pages in this "
                "batch were cached."
            )

        parsed_by_slot: dict[int, VisionPageAnalysis] = {}
        for result in page_results:
            if not isinstance(result, dict):
                raise VisionAnalysisError(
                    "Gemini returned an invalid result in a PDF page batch."
                )
            slot_value = result.get("slot")
            if (
                isinstance(slot_value, bool)
                or not isinstance(slot_value, int)
                or slot_value < 1
                or slot_value > len(pages)
                or slot_value in parsed_by_slot
            ):
                raise VisionAnalysisError(
                    "Gemini returned invalid or duplicate page slots."
                )
            try:
                parsed_by_slot[slot_value] = _parse_page_analysis(result)
            except ValueError as error:
                raise VisionAnalysisError(str(error)) from error
        if set(parsed_by_slot) != set(range(1, len(pages) + 1)):
            raise VisionAnalysisError(
                "Gemini did not return every requested page slot."
            )

        usage = getattr(response, "usage_metadata", None)
        input_tokens = _optional_token_count(
            getattr(usage, "prompt_token_count", None)
        )
        output_tokens = _optional_token_count(
            getattr(usage, "candidates_token_count", None)
        )
        return tuple(
            _with_allocated_usage(
                parsed_by_slot[slot],
                slot - 1,
                len(pages),
                input_tokens,
                output_tokens,
            )
            for slot in range(1, len(pages) + 1)
        )


def iter_rendered_pdf_pages(
    pdf_path: str | Path,
    page_numbers: set[int],
) -> Iterator[RenderedPdfPage]:
    """Render selected one-based pages at 144 DPI while preserving page rotation."""
    path = Path(pdf_path)
    document = pymupdf.open(path)
    try:
        if document.needs_pass:
            raise ValueError(f"{path.name} is password-protected.")
        for page_number in sorted(page_numbers):
            if page_number < 1 or page_number > document.page_count:
                raise ValueError(
                    f"Page {page_number} is outside the range of {path.name}."
                )
            pixmap = document[page_number - 1].get_pixmap(
                matrix=pymupdf.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE),
                alpha=False,
            )
            image_bytes = pixmap.tobytes(
                "jpeg",
                jpg_quality=PDF_JPEG_QUALITY,
            )
            yield RenderedPdfPage(
                page_number=page_number,
                image_bytes=image_bytes,
                image_sha256=hashlib.sha256(image_bytes).hexdigest(),
            )
    finally:
        document.close()


def estimate_page_cost(page_count: int) -> float:
    """Estimate paid-tier cost; actual image tokenization and output vary."""
    input_cost = (
        (ESTIMATED_INPUT_TOKENS_PER_PAGE * page_count)
        * INPUT_PRICE_PER_MILLION_TOKENS
        / 1_000_000
    )
    output_cost = (
        (ESTIMATED_OUTPUT_TOKENS_PER_PAGE * page_count)
        * OUTPUT_PRICE_PER_MILLION_TOKENS
        / 1_000_000
    )
    return input_cost + output_cost


def calculate_paid_tier_cost(input_tokens: int, output_tokens: int) -> float:
    """Estimate standard paid-tier cost from API-reported token counts."""
    return (
        input_tokens * INPUT_PRICE_PER_MILLION_TOKENS
        + output_tokens * OUTPUT_PRICE_PER_MILLION_TOKENS
    ) / 1_000_000


def default_cache_directory() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ClassroomAI" / "vision_pages"
    return Path.home() / ".classroomai" / "vision_pages"


def _create_gemini_runtime() -> tuple[Any, Any]:
    try:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types
    except ImportError as error:
        raise RuntimeError(
            "Gemini dependencies are missing. Install the packages in requirements.txt."
        ) from error

    env_file = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(env_file, override=False)
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Add it to the project .env file and restart."
        )
    return create_gemini_client(genai, api_key.strip(), types), types


def _deserialize_analysis(data: object) -> VisionPageAnalysis:
    if not isinstance(data, dict):
        raise ValueError("the cached page analysis is invalid")
    return VisionPageAnalysis(
        headings=_string_tuple(data["headings"], "headings"),
        extracted_text=_string_value(data["extracted_text"], "extracted_text"),
        visual_description=_string_value(
            data["visual_description"],
            "visual_description",
        ),
        unreadable_content=_string_tuple(
            data["unreadable_content"],
            "unreadable_content",
        ),
        sections=_string_tuple(data.get("sections", []), "sections"),
        summary=_string_value(data.get("summary", ""), "summary"),
        structured_info=_structured_value(data.get("structured_info", {})),
        input_tokens=_optional_token_count(data.get("input_tokens")),
        output_tokens=_optional_token_count(data.get("output_tokens")),
    )


def _parse_page_analysis(data: dict[str, Any]) -> VisionPageAnalysis:
    return VisionPageAnalysis(
        headings=_string_tuple(data.get("headings", []), "headings"),
        extracted_text=_string_value(
            data.get("recognized_text", data.get("extracted_text", "")),
            "recognized_text",
        ),
        visual_description=_string_value(
            data.get("visual_description", ""),
            "visual_description",
        ),
        unreadable_content=_string_tuple(
            data.get("unreadable_content", []),
            "unreadable_content",
        ),
        sections=_string_tuple(data.get("sections", []), "sections"),
        summary=_string_value(data.get("summary", ""), "summary"),
        structured_info=_structured_value(data.get("structured_info", {})),
    )


def _with_allocated_usage(
    analysis: VisionPageAnalysis,
    result_index: int,
    result_count: int,
    input_tokens: int | None,
    output_tokens: int | None,
) -> VisionPageAnalysis:
    return VisionPageAnalysis(
        headings=analysis.headings,
        extracted_text=analysis.extracted_text,
        visual_description=analysis.visual_description,
        unreadable_content=analysis.unreadable_content,
        sections=analysis.sections,
        summary=analysis.summary,
        structured_info=analysis.structured_info,
        input_tokens=_allocate_tokens(input_tokens, result_index, result_count),
        output_tokens=_allocate_tokens(output_tokens, result_index, result_count),
    )


def _allocate_tokens(
    token_count: int | None,
    result_index: int,
    result_count: int,
) -> int | None:
    if token_count is None:
        return None
    base, remainder = divmod(token_count, result_count)
    return base + int(result_index < remainder)


def _string_value(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Gemini returned an invalid {field_name} field.")
    return value.strip()


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"Gemini returned an invalid {field_name} field.")
    return tuple(item.strip() for item in value if item.strip())


def _structured_value(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Gemini returned an invalid structured_info field.")
    return value


def _optional_token_count(value: object) -> int | None:
    if isinstance(value, int):
        return value if value >= 0 else None
    if not isinstance(value, str):
        return None
    try:
        token_count = int(value)
    except (TypeError, ValueError):
        return None
    return token_count if token_count >= 0 else None
