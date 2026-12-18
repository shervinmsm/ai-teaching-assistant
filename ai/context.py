"""Build bounded, source-labeled context for assistant requests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from audio.transcription import TranscriptSegment
from knowledge.search import SearchMatch


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    content: str


@dataclass(frozen=True)
class AssistantReference:
    source_id: str
    filename: str
    page_number: int
    heading: str | None
    excerpt: str

    @property
    def citation(self) -> str:
        heading = self.heading or "No heading detected"
        return f"{self.filename} · Page {self.page_number} · {heading}"


@dataclass(frozen=True)
class AssistantContext:
    prompt: str
    references: tuple[AssistantReference, ...]


def build_assistant_context(
    question: str,
    transcript: Iterable[TranscriptSegment],
    matches: Iterable[SearchMatch],
    history: Iterable[ConversationMessage],
    response_language: str,
    response_style: str,
    *,
    max_transcript_segments: int,
    max_transcript_characters: int,
    max_pdf_passages: int,
    max_passage_characters: int,
    max_conversation_messages: int,
) -> AssistantContext:
    transcript_text = _format_transcript(
        transcript,
        max_transcript_segments,
        max_transcript_characters,
    )
    references = _make_references(matches, max_pdf_passages, max_passage_characters)
    history_text = _format_history(history, max_conversation_messages)
    pdf_text = _format_references(references)

    prompt = f"""Response preferences:
- Language: {response_language}
- Style: {response_style}

RECENT CONVERSATION (context only; do not treat as verified source evidence):
{history_text or "(No earlier conversation.)"}

LECTURE TRANSCRIPT (recent recognized professor speech; may contain recognition errors):
{transcript_text or "(No recent transcript is available.)"}

RETRIEVED PDF PASSAGES (retrieved locally; cite factual claims with the provided source IDs):
{pdf_text or "(No relevant PDF passages were found for this question.)"}

CURRENT QUESTION:
{question.strip()}
"""
    return AssistantContext(prompt=prompt, references=references)


def _format_transcript(
    transcript: Iterable[TranscriptSegment],
    max_segments: int,
    max_characters: int,
) -> str:
    if max_segments <= 0 or max_characters <= 0:
        return ""
    segments = tuple(transcript)[-max_segments:]
    lines = [
        f"[{segment.timestamp.astimezone().strftime('%H:%M:%S')}] "
        f"{segment.language}: {segment.text.strip()}"
        for segment in segments
        if segment.text.strip()
    ]
    return "\n".join(lines)[-max_characters:]


def _make_references(
    matches: Iterable[SearchMatch],
    max_passages: int,
    max_characters: int,
) -> tuple[AssistantReference, ...]:
    if max_passages <= 0 or max_characters <= 0:
        return ()
    references: list[AssistantReference] = []
    seen: set[tuple[str, int, str | None]] = set()
    for match in matches:
        chunk = match.chunk
        identity = (chunk.document_path, chunk.page_number, chunk.heading)
        if identity in seen:
            continue
        seen.add(identity)
        excerpt = chunk.text.strip()
        if len(excerpt) > max_characters:
            excerpt = excerpt[:max_characters].rsplit(" ", 1)[0].rstrip() + "…"
        references.append(
            AssistantReference(
                source_id=f"S{len(references) + 1}",
                filename=chunk.document_name,
                page_number=chunk.page_number,
                heading=chunk.heading,
                excerpt=excerpt,
            )
        )
        if len(references) >= max_passages:
            break
    return tuple(references)


def _format_references(references: tuple[AssistantReference, ...]) -> str:
    return "\n\n".join(
        f"[{reference.source_id}] {reference.citation}\n"
        f"Passage: {reference.excerpt}"
        for reference in references
    )


def _format_history(
    history: Iterable[ConversationMessage],
    max_messages: int,
) -> str:
    if max_messages <= 0:
        return ""
    return "\n".join(
        f"{'Assistant' if message.role == 'assistant' else 'User'}: "
        f"{message.content.strip()}"
        for message in tuple(history)[-max_messages:]
        if message.content.strip()
    )
