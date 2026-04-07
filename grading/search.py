"""Deterministic search ranking helpers for incident triage tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from models import SearchResult
from task_bank import EmailThreadRecord, TaskSpec, TicketRecord

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-]{1,}")
UNKNOWN_TOKENS = {"unknown", "unavailable", "n/a", "none"}


@dataclass(frozen=True, slots=True)
class RankedHit:
    result: SearchResult
    raw_score: float


def tokenize(text: str) -> set[str]:
    """Tokenize text for deterministic lexical overlap scoring."""

    return {token.lower() for token in TOKEN_RE.findall(text.lower())}


def score_text_overlap(query_tokens: set[str], corpus: str, exact_needles: Sequence[str]) -> float:
    """Score a text match using token overlap plus exact-match bonuses."""

    if not query_tokens:
        return 0.0

    corpus_lower = corpus.lower()
    corpus_tokens = tokenize(corpus)
    overlap = len(query_tokens & corpus_tokens) / max(len(query_tokens), 1)

    exact_bonus = 0.0
    for needle in exact_needles:
        normalized = needle.strip().lower()
        if normalized and normalized not in UNKNOWN_TOKENS and normalized in corpus_lower:
            exact_bonus = max(exact_bonus, 0.35)

    return min(1.0, overlap + exact_bonus)


def ticket_snippet(record: TicketRecord) -> str:
    """Prefer the most informative short ticket text for search results."""

    if record.error_message and record.error_message.lower() not in UNKNOWN_TOKENS:
        return record.error_message

    return record.summary if len(record.summary) < 180 else f"{record.summary[:177]}..."


def rank_ticket(record: TicketRecord, query: str) -> RankedHit:
    """Rank a historical ticket against a query."""

    raw_score = score_text_overlap(
        tokenize(query),
        record.search_blob(),
        [record.error_signature, record.ticket_id, record.error_message],
    )
    return RankedHit(
        result=SearchResult(
            result_id=record.ticket_id,
            result_type="ticket",
            title=record.title,
            snippet=ticket_snippet(record),
            relevance=round(raw_score, 3),
        ),
        raw_score=raw_score,
    )


def rank_email(record: EmailThreadRecord, query: str) -> RankedHit:
    """Rank a historical email thread against a query."""

    raw_score = score_text_overlap(
        tokenize(query),
        record.search_blob(),
        [record.thread_id, record.subject],
    )
    snippet = record.body if len(record.body) < 180 else f"{record.body[:177]}..."
    return RankedHit(
        result=SearchResult(
            result_id=record.thread_id,
            result_type="email_thread",
            title=record.subject,
            snippet=snippet,
            relevance=round(raw_score, 3),
        ),
        raw_score=raw_score,
    )


def rank_ticket_search(task: TaskSpec, query: str, top_k: int) -> list[SearchResult]:
    """Return the highest-ranked historical ticket matches."""

    hits = [rank_ticket(record, query) for record in task.searchable_tickets]
    ordered = sorted(hits, key=lambda hit: (-hit.raw_score, hit.result.result_id))
    return [hit.result for hit in ordered[:top_k]]


def rank_email_search(task: TaskSpec, query: str, top_k: int) -> list[SearchResult]:
    """Return the highest-ranked historical email matches."""

    hits = [rank_email(record, query) for record in task.searchable_email_threads]
    ordered = sorted(hits, key=lambda hit: (-hit.raw_score, hit.result.result_id))
    return [hit.result for hit in ordered[:top_k]]


def query_reward(results: Sequence[SearchResult]) -> float:
    """Reward focused queries with stronger top-ranked evidence."""

    if not results:
        return -0.04

    reward = 0.02 + (results[0].relevance * 0.08)
    return round(min(reward, 0.18), 3)
