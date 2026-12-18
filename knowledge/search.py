"""Local BM25 search with Persian normalization and character-ngram matching."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from collections.abc import Iterable
from pathlib import Path
from threading import Lock

from knowledge.database import database_connection, initialize_database
from knowledge.indexer import DocumentChunk
from knowledge.text import persian_character_ngrams, tokenize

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
        query_grams = persian_character_ngrams(query_terms)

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
                document_grams = persian_character_ngrams(tokens)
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


class SQLiteDocumentSearch:
    """Search the persistent local FTS5 index without calling external APIs."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        self._initialized = False
        self._initialization_lock = Lock()

    def search(
        self,
        query: str,
        chunks: Iterable[DocumentChunk] = (),
        limit: int = 5,
    ) -> tuple[SearchMatch, ...]:
        del chunks
        if limit <= 0:
            return ()
        terms = tuple(dict.fromkeys(tokenize(query)))
        if not terms:
            return ()
        terms = terms[-64:]
        match_expression = " OR ".join(f'"{term}"' for term in terms)
        with self._initialization_lock:
            if not self._initialized:
                initialize_database(self.database_path)
                self._initialized = True
        with database_connection(self.database_path) as connection:
            rows = connection.execute(
                """
                SELECT
                    documents.path AS document_path,
                    documents.filename AS document_name,
                    pages.page_number,
                    pages.headings_json,
                    pages.pdf_text_layer,
                    pages.original_text,
                    pages.sections_json,
                    pages.visual_description,
                    pages.ai_summary,
                    pages.structured_info_json,
                    bm25(page_fts, 6.0, 4.0, 2.0, 2.0, 1.0, 1.0) AS relevance
                FROM page_fts
                JOIN pages ON pages.page_id = page_fts.rowid
                JOIN documents ON documents.document_id = pages.document_id
                WHERE page_fts MATCH ? AND pages.status = 'ready'
                  AND documents.status IN ('ready', 'awaiting_approval')
                ORDER BY relevance, documents.filename COLLATE NOCASE,
                         pages.page_number
                LIMIT ?
                """,
                (match_expression, limit),
            ).fetchall()

        matches: list[SearchMatch] = []
        for row in rows:
            headings = _json_string_list(row["headings_json"])
            content = "\n".join(
                value
                for value in (
                    row["pdf_text_layer"],
                    row["original_text"],
                    " ".join(headings),
                    " ".join(_json_string_list(row["sections_json"])),
                    row["visual_description"],
                    row["ai_summary"],
                    row["structured_info_json"],
                )
                if value
            )
            chunk = DocumentChunk(
                chunk_id=f"{row['document_name']}:{row['page_number']}:1",
                document_path=str(row["document_path"]),
                document_name=str(row["document_name"]),
                page_number=int(row["page_number"]),
                heading=headings[0] if headings else None,
                text=content,
            )
            matches.append(SearchMatch(chunk=chunk, score=-float(row["relevance"])))
        return tuple(matches)


def _json_string_list(value: str) -> tuple[str, ...]:
    decoded = json.loads(value)
    if not isinstance(decoded, list) or any(not isinstance(item, str) for item in decoded):
        return ()
    return tuple(decoded)
