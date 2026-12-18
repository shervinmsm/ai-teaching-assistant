"""Local BM25 search with Persian normalization and character-ngram matching."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
import unicodedata
from collections.abc import Iterable

from knowledge.indexer import DocumentChunk

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
PERSIAN_CHARACTERS = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
PERSIAN_TRANSLITERATIONS = str.maketrans({"ك": "ک", "ي": "ی", "ى": "ی"})
ARABIC_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u0640]")
BM25_K1 = 1.5
BM25_B = 0.75


@dataclass(frozen=True)
class SearchMatch:
    """A ranked document chunk with its exact source reference."""

    chunk: DocumentChunk
    score: float


class LocalDocumentSearch:
    """Rank indexed passages without remote services or embedding APIs."""

    def search(
        self,
        query: str,
        chunks: Iterable[DocumentChunk],
        limit: int = 5,
    ) -> tuple[SearchMatch, ...]:
        if limit <= 0:
            return ()
        query_tokens = tokenize(query)
        if not query_tokens:
            return ()

        documents = tuple(chunks)
        if not documents:
            return ()
        tokenized_documents = [tokenize(chunk.text) for chunk in documents]
        document_frequencies: Counter[str] = Counter()
        for tokens in tokenized_documents:
            document_frequencies.update(set(tokens))
        average_length = (
            sum(map(len, tokenized_documents)) / len(tokenized_documents)
            if tokenized_documents
            else 0
        )
        query_terms = tuple(dict.fromkeys(query_tokens))
        query_grams = _persian_character_ngrams(query_terms)

        matches: list[SearchMatch] = []
        for chunk, tokens in zip(documents, tokenized_documents):
            term_counts = Counter(tokens)
            document_length = len(tokens)
            score = 0.0
            for term in query_terms:
                frequency = term_counts[term]
                if not frequency:
                    continue
                frequency_in_documents = document_frequencies[term]
                inverse_frequency = math.log(
                    1
                    + (
                        len(documents)
                        - frequency_in_documents
                        + 0.5
                    )
                    / (frequency_in_documents + 0.5)
                )
                denominator = frequency + BM25_K1 * (
                    1
                    - BM25_B
                    + BM25_B * document_length / max(average_length, 1)
                )
                score += inverse_frequency * (
                    frequency * (BM25_K1 + 1) / denominator
                )

            if query_grams:
                document_grams = _persian_character_ngrams(tokens)
                if document_grams:
                    score += len(query_grams & document_grams) / len(query_grams)
            if score > 0:
                matches.append(SearchMatch(chunk=chunk, score=score))

        matches.sort(
            key=lambda match: (
                -match.score,
                match.chunk.document_name.casefold(),
                match.chunk.page_number,
                match.chunk.chunk_id,
            )
        )
        return tuple(matches[:limit])


def tokenize(text: str) -> tuple[str, ...]:
    """Normalize Unicode and Arabic-script variants before matching words."""
    normalized = unicodedata.normalize("NFKC", text).translate(
        PERSIAN_TRANSLITERATIONS
    )
    normalized = ARABIC_DIACRITICS.sub("", normalized).replace("\u200c", " ")
    return tuple(
        token.casefold()
        for token in TOKEN_PATTERN.findall(normalized)
        if token.strip()
    )


def _persian_character_ngrams(tokens: Iterable[str]) -> set[str]:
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
