"""Deterministic reference policy for showcasing environment interaction."""

from __future__ import annotations

from dataclasses import dataclass

from .observation import (
    build_email_search_query,
    build_ticket_search_query,
    collect_decision_text,
    first_ticket_search_result,
    first_unopened_search_email,
    get_assigned_ticket_view,
    get_visible_linked_thread_ids,
    has_email_search,
    has_opened_historical_email,
    has_opened_non_assigned_ticket,
    has_ticket_search,
    is_informative,
    opened_sections,
    opened_thread_ids,
)
from .telemetry import PolicyDecision
from models import (
    Difficulty,
    IncidentTriageAction,
    ResolutionDecision,
    TicketSection,
    ToolName,
)
DEFAULT_TOP_K = 3
CORE_TICKET_SECTIONS = (
    TicketSection.SUMMARY,
    TicketSection.ERROR_MESSAGE,
    TicketSection.ERROR_SIGNATURE,
    TicketSection.LINKED_EMAILS,
)
CONFIDENCE_BY_DECISION = {
    ResolutionDecision.DUPLICATE: 0.85,
    ResolutionDecision.MISROUTED: 0.80,
    ResolutionDecision.NEEDS_MORE_INFO: 0.60,
}
DECISION_CUES = {
    ResolutionDecision.NEEDS_MORE_INFO: (
        "need more info",
        "need artifacts",
        "need logs",
        "cannot classify",
        "gather",
        "without adb logs",
        "before filing an issue",
    ),
    ResolutionDecision.MISROUTED: (
        "reroute",
        "misrouted",
        "owned by",
        "owner confirmed",
        "route new tickets",
        "belongs to",
    ),
    ResolutionDecision.NEW_ISSUE: (
        "does not match",
        "not the right canonical ticket",
        "new regression",
        "only in reranker-v3",
        "only manifests when",
        "not the same incident",
    ),
    ResolutionDecision.DUPLICATE: (
        "duplicate",
        "same incident",
        "same issue",
        "mark new reports as duplicates",
        "matches",
        "canonical ticket",
    ),
}


@dataclass(slots=True)
class HardcodedPolicy:
    """A deterministic reference policy that demonstrates solid, but imperfect, environment usage."""

    top_k: int = DEFAULT_TOP_K
    label: str = "hardcoded-reference"

    def choose_action(self, observation) -> PolicyDecision:
        assigned_ticket_id = observation.task.assigned_ticket.ticket_id
        assigned_ticket = get_assigned_ticket_view(observation)
        assigned_sections = opened_sections(observation, assigned_ticket_id)

        for section in CORE_TICKET_SECTIONS:
            if section not in assigned_sections:
                return PolicyDecision(
                    action=IncidentTriageAction(
                        tool=ToolName.OPEN_TICKET,
                        ticket_id=assigned_ticket_id,
                        section=section,
                    )
                )

        for thread_id in get_visible_linked_thread_ids(observation):
            if thread_id not in opened_thread_ids(observation):
                return PolicyDecision(action=IncidentTriageAction(tool=ToolName.OPEN_EMAIL_THREAD, thread_id=thread_id))

        if not has_ticket_search(observation):
            return PolicyDecision(
                action=IncidentTriageAction(
                    tool=ToolName.SEARCH_TICKETS,
                    query=build_ticket_search_query(observation),
                    top_k=self.top_k,
                )
            )

        if not has_email_search(observation):
            return PolicyDecision(
                action=IncidentTriageAction(
                    tool=ToolName.SEARCH_EMAIL_THREADS,
                    query=build_email_search_query(observation),
                    top_k=self.top_k,
                )
            )

        top_email_id = first_unopened_search_email(observation)
        if top_email_id is not None and not has_opened_historical_email(observation):
            return PolicyDecision(action=IncidentTriageAction(tool=ToolName.OPEN_EMAIL_THREAD, thread_id=top_email_id))

        decision, canonical_ticket_id, evidence_ids = self.infer_resolution(observation)
        submission_evidence_ids = self.select_submission_evidence(evidence_ids, canonical_ticket_id)
        top_ticket_id = self.select_ticket_for_review(observation)
        needs_ticket_review = (
            decision in {ResolutionDecision.DUPLICATE, ResolutionDecision.NEW_ISSUE}
            and top_ticket_id is not None
            and not has_opened_non_assigned_ticket(observation)
        )
        if needs_ticket_review:
            return PolicyDecision(
                action=IncidentTriageAction(
                    tool=ToolName.OPEN_TICKET,
                    ticket_id=top_ticket_id,
                    section=TicketSection.SUMMARY,
                )
            )

        if assigned_ticket is not None and not is_informative(assigned_ticket.error_signature):
            has_logs = TicketSection.LOGS in assigned_sections
            if not has_logs and not evidence_ids:
                return PolicyDecision(
                    action=IncidentTriageAction(
                        tool=ToolName.OPEN_TICKET,
                        ticket_id=assigned_ticket_id,
                        section=TicketSection.LOGS,
                    )
                )

        return PolicyDecision(
            action=IncidentTriageAction(
                tool=ToolName.SUBMIT_RESOLUTION,
                decision=decision,
                canonical_ticket_id=canonical_ticket_id,
                evidence_ids=submission_evidence_ids,
                confidence=self.infer_confidence(decision, observation.task.difficulty),
            )
        )

    def infer_resolution(
        self,
        observation,
    ) -> tuple[ResolutionDecision, str | None, list[str]]:
        evidence_ids: list[str] = []
        canonical_ticket_id: str | None = None
        decision_text = collect_decision_text(observation)

        if observation.ticket_search_results:
            top_ticket = observation.ticket_search_results[0]
            if top_ticket.relevance >= 0.30:
                canonical_ticket_id = top_ticket.result_id
            for result in observation.ticket_search_results:
                if result.relevance >= 0.12 or result.result_id.lower() in decision_text:
                    evidence_ids.append(result.result_id)

        visible_linked_ids = set(get_visible_linked_thread_ids(observation))
        evidence_ids.extend(
            thread.thread_id
            for thread in observation.opened_email_threads
            if thread.thread_id not in visible_linked_ids
        )

        if self._contains_any(decision_text, DECISION_CUES[ResolutionDecision.NEEDS_MORE_INFO]):
            return ResolutionDecision.NEEDS_MORE_INFO, None, sorted(set(evidence_ids))
        if self._contains_any(decision_text, DECISION_CUES[ResolutionDecision.MISROUTED]):
            return ResolutionDecision.MISROUTED, None, sorted(set(evidence_ids))
        if self._contains_any(decision_text, DECISION_CUES[ResolutionDecision.NEW_ISSUE]):
            return ResolutionDecision.NEW_ISSUE, None, sorted(set(evidence_ids))
        if canonical_ticket_id and self._contains_any(decision_text, DECISION_CUES[ResolutionDecision.DUPLICATE]):
            return ResolutionDecision.DUPLICATE, canonical_ticket_id, sorted(set(evidence_ids))
        return ResolutionDecision.NEW_ISSUE, None, sorted(set(evidence_ids))

    def close(self) -> None:
        return None

    @staticmethod
    def infer_confidence(decision: ResolutionDecision, difficulty: Difficulty) -> float:
        if decision != ResolutionDecision.NEW_ISSUE:
            base_confidence = CONFIDENCE_BY_DECISION[decision]
        else:
            base_confidence = 0.75 if difficulty == Difficulty.HARD else 0.70
        return round(min(base_confidence + 0.15, 0.95), 2)

    @staticmethod
    def select_submission_evidence(
        evidence_ids: list[str],
        canonical_ticket_id: str | None,
    ) -> list[str]:
        unique_evidence_ids = sorted(set(evidence_ids))
        if len(unique_evidence_ids) <= 1:
            return []
        if canonical_ticket_id is not None and canonical_ticket_id in unique_evidence_ids:
            return [canonical_ticket_id]
        email_evidence_ids = [evidence_id for evidence_id in unique_evidence_ids if evidence_id.startswith("EML-")]
        if email_evidence_ids:
            return [email_evidence_ids[0]]
        return unique_evidence_ids[:1]

    def select_ticket_for_review(self, observation) -> str | None:
        decision_text = collect_decision_text(observation)
        for result in observation.ticket_search_results:
            if result.result_id.lower() in decision_text:
                return result.result_id
        return first_ticket_search_result(observation)

    @staticmethod
    def _contains_any(text: str, cues: tuple[str, ...]) -> bool:
        return any(cue in text for cue in cues)
