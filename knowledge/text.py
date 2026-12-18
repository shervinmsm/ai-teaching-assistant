"""Unicode and Persian text normalization shared by SQLite indexing and search."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
PERSIAN_CHARACTERS = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
PERSIAN_TRANSLITERATIONS = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی"})
ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640]")


def normalize_search_text(text: str) -> str:
    """Normalize Unicode and Arabic-script variants for indexed text."""
    normalized = unicodedata.normalize("NFKC", text).translate(
        PERSIAN_TRANSLITERATIONS
    )
    return ARABIC_DIACRITICS.sub("", normalized).replace("\u200c", " ")


def tokenize(text: str) -> tuple[str, ...]:
    return tuple(
        token.casefold()
        for token in TOKEN_PATTERN.findall(normalize_search_text(text))
        if token.strip()
    )


def persian_character_ngrams(tokens: Iterable[str]) -> set[str]:
    grams: set[str] = set()
    for token in tokens:
        if not PERSIAN_CHARACTERS.search(token):
            continue
        padded = f"^{token}$"
        if len(padded) <= 3:
            grams.add(padded)
        else:
            grams.update(padded[index : index + 3] for index in range(len(padded) - 2))
    return grams
