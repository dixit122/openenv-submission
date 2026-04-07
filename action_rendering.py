"""Shared rendering helpers for incident triage actions."""

from __future__ import annotations

from models import IncidentTriageAction, ToolName


def render_action(action: IncidentTriageAction) -> str:
    """Return a stable string representation used in logs and action history."""

    if action.tool == ToolName.OPEN_TICKET:
        return f"open_ticket(ticket_id='{action.ticket_id}', section='{action.section.value}')"

    if action.tool == ToolName.OPEN_EMAIL_THREAD:
        return f"open_email_thread(thread_id='{action.thread_id}')"

    if action.tool == ToolName.SEARCH_TICKETS:
        return f"search_tickets(query='{action.query}', top_k={action.top_k})"

    if action.tool == ToolName.SEARCH_EMAIL_THREADS:
        return f"search_email_threads(query='{action.query}', top_k={action.top_k})"

    evidence = ",".join(action.evidence_ids)
    return (
        "submit_resolution("
        f"decision='{action.decision.value}', canonical_ticket_id='{action.canonical_ticket_id}', "
        f"evidence_ids='{evidence}', confidence={action.confidence:.2f})"
    )
