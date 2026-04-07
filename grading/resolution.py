"""Deterministic grading for submitted triage resolutions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from models import ResolutionDecision
from task_bank import TaskSpec

DECISION_WEIGHT = 0.5
CANONICAL_WEIGHT = 0.2
EVIDENCE_WEIGHT = 0.2
CONFIDENCE_WEIGHT = 0.1
MIN_NORMALIZED_SCORE = 0.01
MAX_NORMALIZED_SCORE = 0.99


@dataclass(frozen=True, slots=True)
class ResolutionGrade:
    normalized_score: float
    reward: float
    breakdown: dict[str, float]
    feedback: str


def clamp_normalized_score(score: float) -> float:
    """Clamp the exposed final score into the configured display range."""

    return round(min(max(score, MIN_NORMALIZED_SCORE), MAX_NORMALIZED_SCORE), 2)


def score_decision(task: TaskSpec, decision: ResolutionDecision) -> float:
    """Score the submitted resolution category."""

    return 1.0 if decision == task.expected_decision else 0.0


def score_canonical_ticket(task: TaskSpec, canonical_ticket_id: str | None) -> float:
    """Score the canonical duplicate target when applicable."""

    if task.expected_decision == ResolutionDecision.DUPLICATE:
        return 1.0 if canonical_ticket_id == task.canonical_ticket_id else 0.0

    return 1.0 if canonical_ticket_id is None else 0.0


def score_evidence(task: TaskSpec, evidence_ids: Sequence[str]) -> float:
    """Score evidence coverage against the task's required evidence ids."""

    required_evidence = set(task.required_evidence_ids)
    submitted_evidence = {item for item in evidence_ids if item}

    if not required_evidence:
        return 1.0

    return len(required_evidence & submitted_evidence) / len(required_evidence)


def score_confidence(task: TaskSpec, confidence: float) -> float:
    """Reward confidence that matches the task's expected confidence level."""

    return max(0.0, 1.0 - abs(confidence - task.expected_confidence))


def efficiency_bonus(task: TaskSpec, decision_score: float, step_count: int) -> float:
    """Reward fast correct resolutions without dominating the final grade."""

    efficient_cutoff = max(4, task.max_steps // 2)
    return 0.08 if decision_score == 1.0 and step_count <= efficient_cutoff else 0.0


def grade_resolution(
    task: TaskSpec,
    decision: ResolutionDecision,
    canonical_ticket_id: str | None,
    evidence_ids: Sequence[str],
    confidence: float,
    step_count: int,
) -> ResolutionGrade:
    """Grade a submitted resolution and return a normalized score and reward."""

    raw_decision_score = score_decision(task, decision)
    decision_component = DECISION_WEIGHT * raw_decision_score
    canonical_component = CANONICAL_WEIGHT * score_canonical_ticket(task, canonical_ticket_id)
    evidence_component = EVIDENCE_WEIGHT * score_evidence(task, evidence_ids)
    confidence_component = CONFIDENCE_WEIGHT * score_confidence(task, confidence)
    bonus_component = efficiency_bonus(task, raw_decision_score, step_count)

    normalized_score = clamp_normalized_score(
        decision_component + canonical_component + evidence_component + confidence_component
    )
    reward = round(min(normalized_score + bonus_component, 1.0), 3)

    required_evidence = set(task.required_evidence_ids)
    submitted_evidence = {item for item in evidence_ids if item}
    breakdown = {
        "decision": round(decision_component, 3),
        "canonical": round(canonical_component, 3),
        "evidence": round(evidence_component, 3),
        "confidence": round(confidence_component, 3),
        "efficiency_bonus": round(bonus_component, 3),
    }
    feedback = (
        f"expected={task.expected_decision.value}; received={decision.value}; "
        f"canonical_expected={task.canonical_ticket_id or 'none'}; "
        f"evidence_matched={sorted(required_evidence & submitted_evidence)}"
    )

    return ResolutionGrade(
        normalized_score=normalized_score,
        reward=reward,
        breakdown=breakdown,
        feedback=feedback,
    )
