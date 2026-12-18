"""Render PDF pages and analyze scanned content with Gemini vision."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

import pymupdf

VISION_MODEL = "gemini-3.1-flash-lite"
VISION_PROMPT_VERSION = 1
PDF_RENDER_SCALE = 2.0
PDF_JPEG_QUALITY = 92
VISION_BATCH_SIZE = 5
MAX_OUTPUT_TOKENS = 3_000
INPUT_PRICE_PER_MILLION_TOKENS = 0.25
OUTPUT_PRICE_PER_MILLION_TOKENS = 1.50
ESTIMATED_INPUT_TOKENS_PER_PAGE = 2_300
ESTIMATED_OUTPUT_TOKENS_PER_PAGE = 1_500

VISION_PROMPT = """Analyze this single scanned course-book PDF page. Read visible
English and Persian (Farsi) text, headings, handwritten notes, tables, equations,
diagrams, and illustrations. Transcribe the text as accurately as it is legible.
Describe meaningful visual information briefly when it is not already clear from
the transcription. Do not infer missing content or guess at illegible words.
Put unclear content in unreadable_content and explain what is unclear. Return
only a JSON object with these fields:
{
  "headings": ["visible section or unit headings"],
  "extracted_text": "visible printed and handwritten text, preserving useful order",
  "visual_description": "concise description of diagrams, tables, equations, or illustrations",
  "unreadable_content": ["specific text or visual details that cannot be read reliably"]
}
Use empty strings or arrays when a field is not applicable. Do not return or
guess a document name or page number; ClassroomAI attaches the exact PDF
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
    input_tokens: int | None = None
    output_tokens: int | None = None

    def searchable_text(self) -> str:
        sections = [self.extracted_text.strip(), self.visual_description.strip()]
        sections.extend(
            f"Unclear or unreadable: {item.strip()}"
            for item in self.unreadable_content
            if item.strip()
        )
        return "\n".join(section for section in sections if section)


class VisionPageCache:
    """Persist successful page analyses outside the project directory."""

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
            return _deserialize_analysis(data)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def save(
        self,
        document_path: str | Path,
        page_number: int,
        image_sha256: str,
        analysis: VisionPageAnalysis,
    ) -> None:
        self.cache_directory.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_path(document_path, page_number, image_sha256)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_directory,
                prefix=f"{cache_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                json.dump(asdict(analysis), temporary_file, ensure_ascii=False)
            temporary_path.replace(cache_path)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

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
    """Analyze one page per request using Google's official Gemini SDK."""

    def __init__(self) -> None:
        self._client: Any | None = None
        self._types: Any | None = None

    def analyze(self, image_bytes: bytes) -> VisionPageAnalysis:
        try:
            if self._client is None or self._types is None:
                self._client, self._types = _create_gemini_runtime()

            response = self._client.models.generate_content(
                model=VISION_MODEL,
                contents=[
                    self._types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/jpeg",
                    ),
                    VISION_PROMPT,
                ],
                config=self._types.GenerateContentConfig(
                    response_mime_type="application/json",
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    temperature=0,
                ),
            )
        except Exception as error:
            raise VisionAnalysisError(
                f"Gemini vision request failed: {type(error).__name__}: {error}"
            ) from error
        response_text = getattr(response, "text", None)
        if not isinstance(response_text, str) or not response_text.strip():
            raise RuntimeError("Gemini returned an empty vision analysis.")
        try:
            payload = json.loads(response_text)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"Gemini returned invalid JSON for a PDF page: {error}"
            ) from error
        if not isinstance(payload, dict):
            raise RuntimeError("Gemini returned an invalid PDF page analysis.")

        usage = getattr(response, "usage_metadata", None)
        return VisionPageAnalysis(
            headings=_string_tuple(payload.get("headings", []), "headings"),
            extracted_text=_string_value(payload.get("extracted_text", ""), "extracted_text"),
            visual_description=_string_value(
                payload.get("visual_description", ""),
                "visual_description",
            ),
            unreadable_content=_string_tuple(
                payload.get("unreadable_content", []),
                "unreadable_content",
            ),
            input_tokens=_optional_token_count(
                getattr(usage, "prompt_token_count", None)
            ),
            output_tokens=_optional_token_count(
                getattr(usage, "candidates_token_count", None)
            ),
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
    return genai.Client(api_key=api_key.strip()), types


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
        input_tokens=_optional_token_count(data.get("input_tokens")),
        output_tokens=_optional_token_count(data.get("output_tokens")),
    )


def _string_value(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Gemini returned an invalid {field_name} field.")
    return value.strip()


def _string_tuple(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"Gemini returned an invalid {field_name} field.")
    return tuple(item.strip() for item in value if item.strip())


def _optional_token_count(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        token_count = int(value)
    except (TypeError, ValueError):
        return None
    return token_count if token_count >= 0 else None
