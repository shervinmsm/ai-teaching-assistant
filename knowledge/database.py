"""Local SQLite storage and FTS5 schema for course-document pages."""

from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
from collections.abc import Generator
from typing import Any

from knowledge.text import normalize_search_text

DATABASE_SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    document_id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    pdf_sha256 TEXT NOT NULL,
    page_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    processed_at TEXT
);

CREATE TABLE IF NOT EXISTS pages (
    page_id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(document_id)
        ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    page_sha256 TEXT NOT NULL,
    pdf_text_layer TEXT NOT NULL DEFAULT '',
    original_text TEXT NOT NULL DEFAULT '',
    headings_json TEXT NOT NULL DEFAULT '[]',
    sections_json TEXT NOT NULL DEFAULT '[]',
    visual_description TEXT NOT NULL DEFAULT '',
    ai_summary TEXT NOT NULL DEFAULT '',
    structured_info_json TEXT NOT NULL DEFAULT '{}',
    unreadable_content_json TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    processing_started_at TEXT,
    processed_at TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    fts_original_text TEXT NOT NULL DEFAULT '',
    fts_headings_text TEXT NOT NULL DEFAULT '',
    fts_sections_text TEXT NOT NULL DEFAULT '',
    fts_visual_description TEXT NOT NULL DEFAULT '',
    fts_ai_summary TEXT NOT NULL DEFAULT '',
    fts_structured_info TEXT NOT NULL DEFAULT '',
    UNIQUE(document_id, page_number)
);

CREATE VIRTUAL TABLE IF NOT EXISTS page_fts USING fts5(
    original_text,
    headings_text,
    sections_text,
    visual_description,
    ai_summary,
    structured_info,
    tokenize = 'unicode61'
);

CREATE TRIGGER IF NOT EXISTS pages_fts_insert AFTER INSERT ON pages BEGIN
    INSERT INTO page_fts(
        rowid, original_text, headings_text, sections_text,
        visual_description, ai_summary, structured_info
    ) VALUES (
        new.page_id, new.fts_original_text, new.fts_headings_text,
        new.fts_sections_text, new.fts_visual_description,
        new.fts_ai_summary, new.fts_structured_info
    );
END;

CREATE TRIGGER IF NOT EXISTS pages_fts_update AFTER UPDATE ON pages BEGIN
    DELETE FROM page_fts WHERE rowid = old.page_id;
    INSERT INTO page_fts(
        rowid, original_text, headings_text, sections_text,
        visual_description, ai_summary, structured_info
    ) VALUES (
        new.page_id, new.fts_original_text, new.fts_headings_text,
        new.fts_sections_text, new.fts_visual_description,
        new.fts_ai_summary, new.fts_structured_info
    );
END;

CREATE TRIGGER IF NOT EXISTS pages_fts_delete AFTER DELETE ON pages BEGIN
    DELETE FROM page_fts WHERE rowid = old.page_id;
END;
"""


def connect_database(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 15000")
    connection.execute("PRAGMA synchronous = NORMAL")
    return connection


@contextmanager
def database_connection(
    database_path: str | Path,
) -> Generator[sqlite3.Connection, None, None]:
    connection = connect_database(database_path)
    try:
        yield connection
    finally:
        connection.close()


def initialize_database(database_path: str | Path) -> None:
    try:
        with database_connection(database_path) as connection:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version > DATABASE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Document cache schema {version} is newer than supported "
                    f"schema {DATABASE_SCHEMA_VERSION}."
                )
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA_SQL)
            connection.execute(f"PRAGMA user_version = {DATABASE_SCHEMA_VERSION}")
            connection.commit()
    except sqlite3.OperationalError as error:
        if "fts5" in str(error).casefold() or "no such module" in str(error).casefold():
            raise RuntimeError(
                "This Python SQLite build does not provide the FTS5 extension."
            ) from error
        raise


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DocumentDatabase:
    """Write and read document/page records through a caller-owned connection."""

    def __init__(self, database_path: str | Path) -> None:
        self.path = Path(database_path)

    def get_document(
        self,
        connection: sqlite3.Connection,
        document_path: str | Path,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            "SELECT * FROM documents WHERE path = ?",
            (str(Path(document_path).resolve()),),
        ).fetchone()
        return dict(row) if row is not None else None

    def begin_document(
        self,
        connection: sqlite3.Connection,
        document_path: str | Path,
        filename: str,
        pdf_sha256: str,
        page_count: int,
    ) -> int:
        path = str(Path(document_path).resolve())
        now = utc_timestamp()
        connection.execute(
            """
            INSERT INTO documents(
                path, filename, pdf_sha256, page_count, status,
                error, created_at, updated_at, processed_at
            ) VALUES (?, ?, ?, ?, 'processing', NULL, ?, ?, NULL)
            ON CONFLICT(path) DO UPDATE SET
                filename = excluded.filename,
                pdf_sha256 = excluded.pdf_sha256,
                page_count = excluded.page_count,
                status = 'processing',
                error = NULL,
                updated_at = excluded.updated_at,
                processed_at = NULL
            """,
            (path, filename, pdf_sha256, page_count, now, now),
        )
        row = connection.execute(
            "SELECT document_id FROM documents WHERE path = ?",
            (path,),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Could not create the cache record for {filename}.")
        return int(row["document_id"])

    def get_page(
        self,
        connection: sqlite3.Connection,
        document_id: int,
        page_number: int,
    ) -> dict[str, Any] | None:
        row = connection.execute(
            """
            SELECT * FROM pages
            WHERE document_id = ? AND page_number = ?
            """,
            (document_id, page_number),
        ).fetchone()
        return dict(row) if row is not None else None

    def get_pages(
        self,
        connection: sqlite3.Connection,
        document_id: int,
    ) -> dict[int, dict[str, Any]]:
        return {
            int(row["page_number"]): dict(row)
            for row in connection.execute(
                "SELECT * FROM pages WHERE document_id = ?",
                (document_id,),
            )
        }

    def upsert_page(
        self,
        connection: sqlite3.Connection,
        *,
        document_id: int,
        page_number: int,
        page_sha256: str,
        pdf_text_layer: str,
        original_text: str,
        headings: list[str] | tuple[str, ...],
        sections: list[str] | tuple[str, ...],
        visual_description: str,
        ai_summary: str,
        structured_info: dict[str, object],
        unreadable_content: list[str] | tuple[str, ...],
        source: str,
        status: str,
        processing_started_at: str | None,
        processed_at: str | None,
        input_tokens: int | None,
        output_tokens: int | None,
        error: str | None = None,
    ) -> None:
        headings_json = _json_text(list(headings))
        sections_json = _json_text(list(sections))
        structured_json = _json_text(structured_info)
        unreadable_json = _json_text(list(unreadable_content))
        values = (
            document_id,
            page_number,
            page_sha256,
            pdf_text_layer,
            original_text,
            headings_json,
            sections_json,
            visual_description,
            ai_summary,
            structured_json,
            unreadable_json,
            source,
            status,
            error,
            processing_started_at,
            processed_at,
            input_tokens,
            output_tokens,
            normalize_search_text(original_text),
            normalize_search_text(" ".join(headings)),
            normalize_search_text(" ".join(sections)),
            normalize_search_text(visual_description),
            normalize_search_text(ai_summary),
            normalize_search_text(_json_text(structured_info)),
        )
        connection.execute(
            """
            INSERT INTO pages(
                document_id, page_number, page_sha256, pdf_text_layer,
                original_text, headings_json, sections_json,
                visual_description, ai_summary, structured_info_json,
                unreadable_content_json, source, status, error,
                processing_started_at, processed_at, input_tokens, output_tokens,
                fts_original_text, fts_headings_text, fts_sections_text,
                fts_visual_description, fts_ai_summary, fts_structured_info
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?
            )
            ON CONFLICT(document_id, page_number) DO UPDATE SET
                page_sha256 = excluded.page_sha256,
                pdf_text_layer = excluded.pdf_text_layer,
                original_text = excluded.original_text,
                headings_json = excluded.headings_json,
                sections_json = excluded.sections_json,
                visual_description = excluded.visual_description,
                ai_summary = excluded.ai_summary,
                structured_info_json = excluded.structured_info_json,
                unreadable_content_json = excluded.unreadable_content_json,
                source = excluded.source,
                status = excluded.status,
                error = excluded.error,
                processing_started_at = excluded.processing_started_at,
                processed_at = excluded.processed_at,
                input_tokens = excluded.input_tokens,
                output_tokens = excluded.output_tokens,
                fts_original_text = excluded.fts_original_text,
                fts_headings_text = excluded.fts_headings_text,
                fts_sections_text = excluded.fts_sections_text,
                fts_visual_description = excluded.fts_visual_description,
                fts_ai_summary = excluded.fts_ai_summary,
                fts_structured_info = excluded.fts_structured_info
            """,
            values,
        )

    def finish_document(
        self,
        connection: sqlite3.Connection,
        document_id: int,
        status: str,
        error: str | None = None,
    ) -> None:
        now = utc_timestamp()
        connection.execute(
            """
            UPDATE documents
            SET status = ?, error = ?, updated_at = ?, processed_at = ?
            WHERE document_id = ?
            """,
            (status, error, now, now, document_id),
        )

    def delete_pages_after(
        self,
        connection: sqlite3.Connection,
        document_id: int,
        page_count: int,
    ) -> None:
        connection.execute(
            """
            DELETE FROM pages
            WHERE document_id = ? AND page_number > ?
            """,
            (document_id, page_count),
        )

    def delete_missing_documents(
        self,
        connection: sqlite3.Connection,
        current_paths: tuple[str, ...],
    ) -> None:
        if not current_paths:
            connection.execute("DELETE FROM documents")
            return
        placeholders = ", ".join("?" for _ in current_paths)
        connection.execute(
            f"DELETE FROM documents WHERE path NOT IN ({placeholders})",
            current_paths,
        )

    def list_documents(
        self,
        connection: sqlite3.Connection,
    ) -> list[dict[str, Any]]:
        documents: list[dict[str, Any]] = []
        rows = connection.execute(
            "SELECT * FROM documents ORDER BY filename COLLATE NOCASE"
        )
        for document_row in rows:
            document = dict(document_row)
            pages = connection.execute(
                """
                SELECT page_number, original_text, visual_description,
                       ai_summary, status, source
                FROM pages
                WHERE document_id = ?
                ORDER BY page_number
                """,
                (document["document_id"],),
            ).fetchall()
            document["chunk_count"] = sum(
                bool(
                    page["original_text"]
                    or page["visual_description"]
                    or page["ai_summary"]
                )
                for page in pages
            )
            document["ocr_pages"] = tuple(
                int(page["page_number"])
                for page in pages
                if page["status"] in ("awaiting_approval", "processing", "partial", "error")
            )
            document["vision_page_count"] = sum(
                page["source"] == "gemini"
                for page in pages
            )
            documents.append(document)
        return documents


def _json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
