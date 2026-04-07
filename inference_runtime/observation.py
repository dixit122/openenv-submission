"""Observation helpers shared by the hardcoded and model policies."""

from __future__ import annotations

import re
from dataclasses import dataclass

from models import IncidentTriageObservation, TicketSection

UNKNOWN_VALUES = {"unknown", "unavailable", "n/a", "none", ""}
QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{1,}")
STOPWORDS = {
    "after",
    "again",
    "also",
    "and",
    "because",
    "before",
    "current",
    "customer",
    "fails",
    "failure",
    "from",
    "have",
    "into",
    "issue",
    "only",
    "report",
    "reported",
    "reports",
    "support",
    "that",
    "the",
    "their",
    "them",
    "this",
    "when",
    "with",
}
SEARCH_TICKETS_PREFIX = "search_tickets("
SEARCH_EMAIL_THREADS_PREFIX = "search_email_threads("


@dataclass(frozen=True, slots=True)
class ActionHints:
    """Currently valid ids and sections the model is allowed to reference."""

    open_ticket_targets: dict[str, tuple[TicketSection, ...]]
    open_email_thread_ids: tuple[str, ...]
    canonical_ticket_ids: tuple[str, ...]
    submit_evidence_ids: tuple[str, ...]

    def allowed_sections(self, ticket_id: str) -> tuple[TicketSection, ...]:
        return self.open_ticket_targets.get(ticket_id, ())

    def as_prompt_payload(self) -> dict[str, object]:
        return {
            "allowed_open_ticket_targets": {
                ticket_id: [section.value for section in sections]
                for ticket_id, sections in self.open_ticket_targets.items()
            },
            "allowed_open_email_thread_ids": list(self.open_email_thread_ids),
            "allowed_canonical_ticket_ids": list(self.canonical_ticket_ids),
            "allowed_submit_evidence_ids": list(self.submit_evidence_ids),
        }


def normalize_text(value: str | None) -> str:
    return (value or "").strip().lower()


def is_informative(value: str | None) -> bool:
    return normalize_text(value) not in UNKNOWN_VALUES and bool((value or "").strip())


def pick_useful_fragment(*candidates: str | None) -> str:
    for candidate in candidates:
        if is_informative(candidate):
            return (candidate or "").strip()
    return ""


def compact_query(*fragments: str | None, max_tokens: int = 14) -> str:
    """Build a concise query from informative fragments without task-specific leakage."""

    tokens: list[str] = []
    seen: set[str] = set()

    for fragment in fragments:
        for token in QUERY_TOKEN_RE.findall(fragment or ""):
            normalized = token.lower()
            if normalized in seen or normalized in STOPWORDS or normalized in UNKNOWN_VALUES:
                continue
            seen.add(normalized)
            tokens.append(token)
            if len(tokens) >= max_tokens:
                return " ".join(tokens)

    if tokens:
        return " ".join(tokens)

    for fragment in fragments:
        if is_informative(fragment):
            return " ".join((fragment or "").split()[:max_tokens])

    return ""


def opened_sections(observation: IncidentTriageObservation, ticket_id: str) -> set[TicketSection]:
    return set(observation.opened_sections.get(ticket_id, []))


def opened_thread_ids(observation: IncidentTriageObservation) -> set[str]:
    return set(observation.opened_email_thread_ids)


def has_ticket_search(observation: IncidentTriageObservation) -> bool:
    return any(item.startswith(SEARCH_TICKETS_PREFIX) for item in observation.action_history)


def has_email_search(observation: IncidentTriageObservation) -> bool:
    return any(item.startswith(SEARCH_EMAIL_THREADS_PREFIX) for item in observation.action_history)


def get_ticket_view(observation: IncidentTriageObservation, ticket_id: str):
    for ticket in observation.opened_tickets:
        if ticket.header.ticket_id == ticket_id:
            return ticket
    return None


def get_assigned_ticket_view(observation: IncidentTriageObservation):
    return get_ticket_view(observation, observation.task.assigned_ticket.ticket_id)


def get_visible_linked_thread_ids(observation: IncidentTriageObservation) -> list[str]:
    assigned_ticket = get_assigned_ticket_view(observation)
    if assigned_ticket is None:
        return []
    return list(assigned_ticket.linked_email_thread_ids)


def get_current_opened_email(observation: IncidentTriageObservation):
    current_linked_ids = set(get_visible_linked_thread_ids(observation))
    for thread in observation.opened_email_threads:
        if thread.thread_id in current_linked_ids:
            return thread
    return None


def has_current_linked_email_open(observation: IncidentTriageObservation) -> bool:
    current_linked_ids = set(get_visible_linked_thread_ids(observation))
    return any(thread.thread_id in current_linked_ids for thread in observation.opened_email_threads)


def build_ticket_search_query(observation: IncidentTriageObservation) -> str:
    ticket = get_assigned_ticket_view(observation)
    if ticket is None:
        return compact_query(observation.task.assigned_ticket.title)

    return compact_query(
        ticket.error_signature,
        ticket.error_message,
        ticket.summary,
        ticket.header.title,
    )


def build_email_search_query(observation: IncidentTriageObservation) -> str:
    ticket = get_assigned_ticket_view(observation)
    current_email = get_current_opened_email(observation)
    if current_email is not None:
        return compact_query(
            current_email.subject,
            current_email.body,
            ticket.error_message if ticket else None,
            ticket.error_signature if ticket else None,
        )

    return build_ticket_search_query(observation)


def collect_decision_text(observation: IncidentTriageObservation) -> str:
    parts: list[str] = []
    assigned_ticket = get_assigned_ticket_view(observation)
    if assigned_ticket is not None:
        parts.extend(
            [
                assigned_ticket.header.title,
                assigned_ticket.summary or "",
                assigned_ticket.error_message or "",
                assigned_ticket.error_signature or "",
                assigned_ticket.logs or "",
            ]
        )

    for ticket in observation.opened_tickets:
        if ticket.is_assigned_ticket:
            continue
        parts.extend(
            [
                ticket.header.title,
                ticket.summary or "",
                ticket.error_message or "",
                ticket.error_signature or "",
            ]
        )

    parts.extend(result.title for result in observation.ticket_search_results)
    parts.extend(result.snippet for result in observation.ticket_search_results)
    parts.extend(result.title for result in observation.email_search_results)
    parts.extend(result.snippet for result in observation.email_search_results)
    parts.extend(thread.subject for thread in observation.opened_email_threads)
    parts.extend(thread.body for thread in observation.opened_email_threads)
    return "\n".join(part for part in parts if part).lower()


def first_unopened_search_email(observation: IncidentTriageObservation) -> str | None:
    already_opened = opened_thread_ids(observation)
    visible_linked_ids = set(get_visible_linked_thread_ids(observation))
    for result in observation.email_search_results:
        if result.result_id in already_opened or result.result_id in visible_linked_ids:
            continue
        return result.result_id
    return None


def has_opened_historical_email(observation: IncidentTriageObservation) -> bool:
    visible_linked_ids = set(get_visible_linked_thread_ids(observation))
    return any(thread.thread_id not in visible_linked_ids for thread in observation.opened_email_threads)


def first_ticket_search_result(observation: IncidentTriageObservation) -> str | None:
    opened_ticket_ids = {ticket.header.ticket_id for ticket in observation.opened_tickets}
    for result in observation.ticket_search_results:
        if result.result_id in opened_ticket_ids:
            continue
        return result.result_id
    return None


def has_opened_non_assigned_ticket(observation: IncidentTriageObservation) -> bool:
    return any(not ticket.is_assigned_ticket for ticket in observation.opened_tickets)


def remaining_steps(observation: IncidentTriageObservation) -> int:
    return max(0, observation.task.max_steps - len(observation.action_history))


def build_action_hints(observation: IncidentTriageObservation) -> ActionHints:
    assigned_ticket_id = observation.task.assigned_ticket.ticket_id
    discovered_ticket_ids = {assigned_ticket_id}
    discovered_ticket_ids.update(ticket.header.ticket_id for ticket in observation.opened_tickets)
    discovered_ticket_ids.update(result.result_id for result in observation.ticket_search_results)

    open_ticket_targets: dict[str, tuple[TicketSection, ...]] = {}
    for ticket_id in sorted(discovered_ticket_ids):
        remaining_sections = tuple(
            section for section in TicketSection if section not in opened_sections(observation, ticket_id)
        )
        if remaining_sections:
            open_ticket_targets[ticket_id] = remaining_sections

    discovered_thread_ids = set(get_visible_linked_thread_ids(observation))
    discovered_thread_ids.update(thread.thread_id for thread in observation.opened_email_threads)
    discovered_thread_ids.update(result.result_id for result in observation.email_search_results)
    available_email_ids = tuple(
        sorted(thread_id for thread_id in discovered_thread_ids if thread_id not in opened_thread_ids(observation))
    )

    return ActionHints(
        open_ticket_targets=open_ticket_targets,
        open_email_thread_ids=available_email_ids,
        canonical_ticket_ids=tuple(sorted(discovered_ticket_ids)),
        submit_evidence_ids=tuple(sorted(discovered_ticket_ids | discovered_thread_ids)),
    )
