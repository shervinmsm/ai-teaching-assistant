"""Build bounded, source-labeled context for assistant requests."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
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
    estimated_input_tokens_before: int
    estimated_input_tokens: int
    history_characters: int
    pdf_context_characters: int
    prompt_characters: int
    retrieved_passage_count: int
    retained_passage_count: int
    passage_character_limit: int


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
    max_history_characters: int = 2_500,
    max_recent_history_messages: int = 4,
    include_pdf_context: bool = True,
) -> AssistantContext:
    transcript_text = _format_transcript(
        transcript,
        max_transcript_segments,
        max_transcript_characters,
    )
    matches = tuple(matches)
    references = _make_references(matches, max_pdf_passages, max_passage_characters)
    pdf_text = _format_references(references)
    history_messages = tuple(history)
    history_text = _format_history(
        history_messages,
        max_conversation_messages,
        max_history_characters,
        max_recent_history_messages,
        pdf_text,
    )
    raw_history_text = _format_raw_history(
        history_messages,
        max_conversation_messages,
    )

    pdf_section = ""
    if include_pdf_context:
        pdf_section = f"""
RETRIEVED PDF PASSAGES (retrieved locally; cite factual claims with the provided source IDs):
{pdf_text or "(No relevant PDF passages were found for this question.)"}
"""

    prompt = f"""Response preferences:
- Language: {response_language}
- Style: {response_style}

RECENT CONVERSATION (context only; do not treat as verified source evidence):
{history_text or "(No earlier conversation.)"}

LECTURE TRANSCRIPT (recent recognized professor speech; may contain recognition errors):
{transcript_text or "(No recent transcript is available.)"}
{pdf_section}
CURRENT QUESTION:
{question.strip()}
"""
    prompt_characters = len(prompt)
    before_prompt_characters = (
        prompt_characters - len(history_text) + len(raw_history_text)
    )
    return AssistantContext(
        prompt=prompt,
        references=references,
        estimated_input_tokens_before=_estimate_tokens(before_prompt_characters),
        estimated_input_tokens=_estimate_tokens(prompt_characters),
        history_characters=len(history_text),
        pdf_context_characters=len(pdf_text),
        prompt_characters=prompt_characters,
        retrieved_passage_count=len(matches),
        retained_passage_count=len(references),
        passage_character_limit=max_passage_characters,
    )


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
    passage_texts: list[str] = []
    for match in matches:
        chunk = match.chunk
        identity = (chunk.document_path, chunk.page_number, chunk.heading)
        if identity in seen:
            continue
        seen.add(identity)
        excerpt = chunk.text.strip()
        if len(excerpt) > max_characters:
            excerpt = excerpt[:max_characters].rsplit(" ", 1)[0].rstrip() + "…"
        normalized_excerpt = _normalize_text(excerpt)
        duplicate_of: int | None = None
        for index, existing_text in enumerate(passage_texts):
            if _is_near_duplicate(normalized_excerpt, existing_text):
                duplicate_of = index + 1
                break
        if duplicate_of is not None:
            excerpt = (
                f"Near-duplicate of [S{duplicate_of}]; "
                "passage omitted to avoid repetition."
            )
        references.append(
            AssistantReference(
                source_id=f"S{len(references) + 1}",
                filename=chunk.document_name,
                page_number=chunk.page_number,
                heading=chunk.heading,
                excerpt=excerpt,
            )
        )
        passage_texts.append(normalized_excerpt)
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
    history: tuple[ConversationMessage, ...],
    max_messages: int,
    max_characters: int,
    max_recent_messages: int,
    pdf_context: str,
) -> str:
    if max_messages <= 0 or max_characters <= 0:
        return ""
    messages = history[-max_messages:]
    recent_count = min(max(0, max_recent_messages), len(messages))
    recent_messages = messages[-recent_count:] if recent_count else ()
    older_messages = messages[:-recent_count] if recent_count else messages
    recent_text = "\n".join(
        _format_history_message(message)
        for message in recent_messages
        if message.content.strip()
    )
    remaining_characters = max(0, max_characters - len(recent_text))
    older_summary = _summarize_history(
        older_messages,
        pdf_context,
        remaining_characters,
    )
    if older_summary:
        return f"{older_summary}\n{recent_text}".rstrip()
    return recent_text


def _format_raw_history(
    history: tuple[ConversationMessage, ...],
    max_messages: int,
) -> str:
    if max_messages <= 0:
        return ""
    return "\n".join(
        _format_history_message(message)
        for message in history[-max_messages:]
        if message.content.strip()
    )


def _format_history_message(message: ConversationMessage) -> str:
    role = "Assistant" if message.role == "assistant" else "User"
    return f"{role}: {message.content.strip()}"


def _summarize_history(
    messages: tuple[ConversationMessage, ...],
    pdf_context: str,
    max_characters: int,
) -> str:
    if max_characters <= 0:
        return ""
    summary_lines: list[str] = []
    citation_lines: list[str] = []
    normalized_pdf_context = _normalize_text(pdf_context)
    for message in messages:
        content = message.content.strip()
        if not content:
            continue
        role = "Assistant" if message.role == "assistant" else "User"
        fragments = _history_fragments(content)
        kept_fragments: list[str] = []
        for fragment in fragments:
            if fragment == "Previously cited PDF references:":
                continue
            if _is_citation_line(fragment):
                citation_lines.append(fragment)
                continue
            if _is_pdf_duplicate(fragment, normalized_pdf_context):
                continue
            kept_fragments.append(fragment)
        if kept_fragments:
            summary_lines.append(
                f"{role}: {' '.join(kept_fragments[:3])}"
            )
    if citation_lines:
        summary_lines.append("Previously cited PDF references:")
        summary_lines.extend(
            f"- {citation}"
            for citation in tuple(dict.fromkeys(citation_lines))[:5]
        )
    if not summary_lines:
        return ""
    summary = "Earlier conversation summary:\n" + "\n".join(summary_lines)
    return _truncate_text(summary, max_characters)


def _history_fragments(content: str) -> tuple[str, ...]:
    fragments = re.split(r"(?<=[.!?؟])\s+|\n+", content)
    return tuple(fragment.strip() for fragment in fragments if fragment.strip())


def _is_citation_line(fragment: str) -> bool:
    return fragment.startswith("- ") and " · Page " in fragment


def _is_pdf_duplicate(fragment: str, normalized_pdf_context: str) -> bool:
    normalized_fragment = _normalize_text(fragment)
    if len(normalized_fragment) < 30 or not normalized_pdf_context:
        return False
    return (
        normalized_fragment in normalized_pdf_context
        or SequenceMatcher(
            None,
            normalized_fragment,
            normalized_pdf_context,
        ).ratio() >= 0.90
    )


def _normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE))


def _is_near_duplicate(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left == right:
        return True
    if len(left) < 40 or len(right) < 40:
        return False
    return SequenceMatcher(None, left, right).ratio() >= 0.90


def _truncate_text(text: str, max_characters: int) -> str:
    if len(text) <= max_characters:
        return text
    if max_characters <= 1:
        return text[:max_characters]
    return text[: max_characters - 1].rsplit(" ", 1)[0].rstrip() + "…"


def _estimate_tokens(characters: int) -> int:
    return max(1, (characters + 3) // 4)
