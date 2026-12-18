"""Extract searchable text and likely headings from course PDFs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from statistics import median
from typing import Any
import unicodedata

import pymupdf

MIN_PAGE_TEXT_CHARACTERS = 20
MAX_HEADING_CHARACTERS = 120
MAX_HEADING_WORDS = 18


@dataclass(frozen=True)
class PdfPage:
    """Extracted content from one one-based PDF page."""

    page_number: int
    text: str
    headings: tuple[str, ...]
    requires_ocr: bool
    vision_analyzed: bool = False


class PdfProcessingError(RuntimeError):
    """A PDF could not be opened or read as a supported document."""


def extract_pdf_pages(pdf_path: str | Path) -> tuple[PdfPage, ...]:
    """Extract page text and heading candidates without performing OCR."""
    path = Path(pdf_path)
    if path.suffix.casefold() != ".pdf":
        raise PdfProcessingError(f"{path.name} is not a PDF file.")
    if not path.is_file():
        raise PdfProcessingError(f"{path.name} no longer exists.")

    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, OSError, ValueError) as error:
        raise PdfProcessingError(f"Could not open {path.name}: {error}") from error

    pages: list[PdfPage] = []
    try:
        if document.needs_pass:
            raise PdfProcessingError(
                f"{path.name} is password-protected and cannot be indexed."
            )
        for page_index in range(document.page_count):
            page = document[page_index]
            raw_text = page.get_text("text", sort=True)
            structured = page.get_text("dict", sort=True)
            if not isinstance(raw_text, str) or not isinstance(structured, dict):
                raise PdfProcessingError(
                    f"Could not extract text from page {page_index + 1} of {path.name}."
                )
            text = unicodedata.normalize("NFKC", raw_text).strip()
            headings = _extract_headings(structured)
            character_count = sum(character.isalnum() for character in text)
            has_images = bool(page.get_images())
            pages.append(
                PdfPage(
                    page_number=page_index + 1,
                    text=text,
                    headings=headings,
                    requires_ocr=(
                        has_images and character_count < MIN_PAGE_TEXT_CHARACTERS
                    ),
                )
            )
    except PdfProcessingError:
        raise
    except (pymupdf.FileDataError, OSError, RuntimeError, ValueError) as error:
        raise PdfProcessingError(f"Could not read {path.name}: {error}") from error
    finally:
        document.close()
    return tuple(pages)


def _extract_headings(page_data: dict[str, Any]) -> tuple[str, ...]:
    spans_by_line: list[tuple[str, float, bool]] = []
    font_sizes: list[float] = []
    for block in page_data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(str(span.get("text", "")) for span in spans).strip()
            if not text:
                continue
            sizes = [
                float(span["size"])
                for span in spans
                if span.get("text", "").strip() and span.get("size") is not None
            ]
            if not sizes:
                continue
            font_size = max(sizes)
            is_bold = any(
                "bold" in str(span.get("font", "")).casefold()
                or bool(int(span.get("flags", 0)) & 16)
                for span in spans
            )
            spans_by_line.append((text, font_size, is_bold))
            font_sizes.extend(sizes)

    if not font_sizes:
        return ()
    body_size = median(font_sizes)
    headings: list[str] = []
    for text, font_size, is_bold in spans_by_line:
        normalized = re.sub(r"\s+", " ", text)
        normalized = unicodedata.normalize("NFKC", normalized)
        words = normalized.split()
        if (
            len(normalized) <= MAX_HEADING_CHARACTERS
            and len(words) <= MAX_HEADING_WORDS
            and not normalized.endswith((".", "!", "?", "؟", "。"))
            and (font_size >= body_size * 1.2 or (is_bold and len(words) <= 12))
            and normalized not in headings
        ):
            headings.append(normalized)
    return tuple(headings)
