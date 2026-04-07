"""Helpers for parsing, normalizing, and validating model-generated actions."""

from __future__ import annotations

import json
from typing import Any

from .observation import (
    ActionHints,
    get_visible_linked_thread_ids,
    has_current_linked_email_open,
    has_email_search,
    has_opened_historical_email,
    has_opened_non_assigned_ticket,
    has_ticket_search,
    opened_sections,
)
from models import IncidentTriageAction, ResolutionDecision, TicketSection, ToolName

DIAGNOSTIC_SECTIONS = {
    TicketSection.ERROR_MESSAGE,
    TicketSection.ERROR_SIGNATURE,
    TicketSection.LOGS,
    TicketSection.METADATA,
    TicketSection.STACK_TRACE,
}


def extract_first_json(text: str) -> dict[str, Any]:
    """Extract the outermost JSON object from a model response."""

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return json.loads(text[start : end + 1])


def normalize_model_action_payload(payload: dict[str, Any], hints: ActionHints) -> dict[str, Any]:
    """Map common model-output variants into the strict action schema."""

    if not isinstance(payload, dict):
        raise ValueError("Model output must be a JSON object.")

    normalized: dict[str, Any] = {}

    tool = payload.get("tool", payload.get("action"))
    if tool is not None:
        normalized["tool"] = tool

    tool_name = str(tool).strip() if tool is not None else ""

    if tool_name == ToolName.OPEN_TICKET.value:
        ticket_id = payload.get("ticket_id") or payload.get("ticket") or payload.get("id")
        if ticket_id is not None:
            normalized["ticket_id"] = ticket_id

        section = payload.get("section") or payload.get("ticket_section") or payload.get("field")
        if section is None and ticket_id is not None:
            field_candidates = payload.get("fields", payload.get("sections"))
            if isinstance(field_candidates, list):
                allowed_sections = {item.value for item in hints.allowed_sections(str(ticket_id))}
                for candidate in field_candidates:
                    candidate_value = str(candidate).strip()
                    if candidate_value in allowed_sections:
                        section = candidate_value
                        break
        if section is not None:
            normalized["section"] = section

    elif tool_name == ToolName.OPEN_EMAIL_THREAD.value:
        thread_id = payload.get("thread_id") or payload.get("thread") or payload.get("id")
        if thread_id is not None:
            normalized["thread_id"] = thread_id

    elif tool_name in {ToolName.SEARCH_TICKETS.value, ToolName.SEARCH_EMAIL_THREADS.value}:
        query = payload.get("query") or payload.get("search_query") or payload.get("text")
        if query is not None:
            normalized["query"] = query
        if payload.get("top_k") is not None:
            normalized["top_k"] = payload["top_k"]

    elif tool_name == ToolName.SUBMIT_RESOLUTION.value:
        decision = payload.get("decision") or payload.get("resolution") or payload.get("classification")
        if decision is not None:
            normalized["decision"] = decision

        canonical_ticket_id = payload.get("canonical_ticket_id", payload.get("canonical"))
        if canonical_ticket_id is not None:
            normalized["canonical_ticket_id"] = canonical_ticket_id

        evidence_ids = payload.get("evidence_ids", payload.get("evidence"))
        if isinstance(evidence_ids, str):
            evidence_ids = [item.strip() for item in evidence_ids.split(",") if item.strip()]
        if evidence_ids is not None:
            normalized["evidence_ids"] = evidence_ids

        if payload.get("confidence") is not None:
            normalized["confidence"] = payload["confidence"]

    return normalized


def validate_candidate_action(action: IncidentTriageAction, observation, hints: ActionHints) -> str | None:
    """Reject actions that refer to unavailable ids or already-opened sections."""

    if action.tool == ToolName.OPEN_TICKET:
        allowed_sections = {section.value for section in hints.allowed_sections(action.ticket_id or "")}
        if action.ticket_id is None or action.section is None:
            return "open_ticket requires ticket_id and section."
        if action.section.value not in allowed_sections:
            return f"ticket_id={action.ticket_id} with section={action.section.value} is not currently allowed."

    elif action.tool == ToolName.OPEN_EMAIL_THREAD:
        if action.thread_id not in hints.open_email_thread_ids:
            return f"thread_id={action.thread_id} is not currently allowed."

    elif action.tool == ToolName.SUBMIT_RESOLUTION:
        known_canonical_ids = set(hints.canonical_ticket_ids)
        known_evidence_ids = set(hints.submit_evidence_ids)
        assigned_ticket_id = observation.task.assigned_ticket.ticket_id
        assigned_opened_sections = opened_sections(observation, assigned_ticket_id)

        if TicketSection.SUMMARY not in assigned_opened_sections:
            return "Review the assigned ticket summary before submitting."

        if not (assigned_opened_sections & DIAGNOSTIC_SECTIONS):
            return "Inspect at least one diagnostic section on the assigned ticket before submitting."

        if TicketSection.LINKED_EMAILS not in assigned_opened_sections:
            return "Review the assigned ticket's linked_emails section before submitting."

        visible_linked_ids = get_visible_linked_thread_ids(observation)
        if visible_linked_ids and not has_current_linked_email_open(observation):
            return "Open the current linked email thread before submitting."

        if not has_ticket_search(observation) and not has_email_search(observation):
            return "Run at least one historical search before submitting."

        if (
            observation.ticket_search_results or observation.email_search_results
        ) and not (has_opened_non_assigned_ticket(observation) or has_opened_historical_email(observation)):
            return "Open at least one historical search result before submitting."

        if not action.evidence_ids:
            return "Submit at least one supporting evidence id."

        if (
            action.decision == ResolutionDecision.DUPLICATE
            and action.canonical_ticket_id == assigned_ticket_id
        ):
            return "A duplicate resolution must point to a historical canonical ticket, not the assigned ticket."

        if action.canonical_ticket_id and action.canonical_ticket_id not in known_canonical_ids:
            return f"canonical_ticket_id={action.canonical_ticket_id} has not been discovered."

        unknown_evidence = sorted(
            evidence_id for evidence_id in action.evidence_ids if evidence_id not in known_evidence_ids
        )
        if unknown_evidence:
            return f"evidence_ids contain undiscovered ids: {unknown_evidence}"

    return None
