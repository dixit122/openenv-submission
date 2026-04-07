import pytest

from models import (
    IncidentTriageAction,
    ResolutionDecision,
    TicketSection,
    ToolName,
)
from server.incident_triage_environment import IncidentTriageEnvironment
from task_bank import TaskSpec, get_task, list_task_ids


def test_dataset_loads_from_json_files() -> None:
    task_ids = list_task_ids()
    assert len(task_ids) >= 3
    assert "easy_obvious_duplicate" in task_ids
    task = get_task("easy_obvious_duplicate")
    assert task.dataset_file.endswith(".json")


def test_reset_returns_task_summary() -> None:
    env = IncidentTriageEnvironment()
    observation = env.reset(task_id="easy_obvious_duplicate")

    assert observation.task.task_id == "easy_obvious_duplicate"
    assert observation.task.assigned_ticket.ticket_id == "INC-1042"
    assert TicketSection.ERROR_MESSAGE in observation.available_sections
    assert observation.done is False
    assert observation.reward == 0.0


def test_reset_metadata_does_not_leak_required_evidence_ids() -> None:
    env = IncidentTriageEnvironment()
    observation = env.reset(task_id="easy_obvious_duplicate")
    assert "required_evidence_ids" not in observation.metadata


def test_open_ticket_requires_search_discovery() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")

    blocked = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="BUG-873",
            section=TicketSection.SUMMARY,
        )
    )
    assert blocked.last_action_error is not None
    assert "not discoverable yet" in blocked.last_action_error
    assert blocked.reward < 0.0

    searched = env.step(
        IncidentTriageAction(
            tool=ToolName.SEARCH_TICKETS,
            query="TaxComputationNullCurrencyError VAT currency null",
            top_k=3,
        )
    )
    assert any(result.result_id == "BUG-873" for result in searched.ticket_search_results)

    opened = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="BUG-873",
            section=TicketSection.SUMMARY,
        )
    )
    assert opened.last_action_error is None
    assert any(ticket.header.ticket_id == "BUG-873" for ticket in opened.opened_tickets)


def test_open_email_thread_requires_discovery() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")

    blocked_current = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-1042-CURRENT",
        )
    )
    assert blocked_current.last_action_error is not None
    assert "not discoverable yet" in blocked_current.last_action_error

    env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="INC-1042",
            section=TicketSection.LINKED_EMAILS,
        )
    )
    current_opened = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-1042-CURRENT",
        )
    )
    assert current_opened.last_action_error is None
    assert any(thread.thread_id == "EML-1042-CURRENT" for thread in current_opened.opened_email_threads)

    blocked_historical = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-771",
        )
    )
    assert blocked_historical.last_action_error is not None
    assert "not discoverable yet" in blocked_historical.last_action_error

    searched = env.step(
        IncidentTriageAction(
            tool=ToolName.SEARCH_EMAIL_THREADS,
            query="checkout 500 VAT currency duplicate",
            top_k=3,
        )
    )
    assert any(result.result_id == "EML-771" for result in searched.email_search_results)

    historical_opened = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-771",
        )
    )
    assert historical_opened.last_action_error is None
    assert any(thread.thread_id == "EML-771" for thread in historical_opened.opened_email_threads)


def test_search_email_threads_only_returns_historical_threads() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")
    env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="INC-1042",
            section=TicketSection.LINKED_EMAILS,
        )
    )
    observation = env.step(
        IncidentTriageAction(
            tool=ToolName.SEARCH_EMAIL_THREADS,
            query="checkout 500 VAT currency duplicate",
            top_k=3,
        )
    )

    assert observation.email_search_results
    assert observation.email_search_results[0].result_id == "EML-771"
    assert all(result.result_id != "EML-1042-CURRENT" for result in observation.email_search_results)


def test_open_rewards_are_not_boosted_by_required_evidence_membership() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")

    env.step(
        IncidentTriageAction(
            tool=ToolName.SEARCH_TICKETS,
            query="TaxComputationNullCurrencyError VAT currency null",
            top_k=3,
        )
    )

    required_ticket_reward = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="BUG-873",
            section=TicketSection.ERROR_MESSAGE,
        )
    ).reward
    non_required_ticket_reward = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="BUG-812",
            section=TicketSection.ERROR_MESSAGE,
        )
    ).reward
    assert required_ticket_reward == non_required_ticket_reward == 0.06

    env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="INC-1042",
            section=TicketSection.LINKED_EMAILS,
        )
    )
    env.step(
        IncidentTriageAction(
            tool=ToolName.SEARCH_EMAIL_THREADS,
            query="checkout 500 VAT currency duplicate",
            top_k=3,
        )
    )

    required_email_reward = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-771",
        )
    ).reward
    non_required_email_reward = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_EMAIL_THREAD,
            thread_id="EML-632",
        )
    ).reward
    assert required_email_reward == non_required_email_reward == 0.05


def test_duplicate_submission_scores_high() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")
    env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="INC-1042",
            section=TicketSection.ERROR_MESSAGE,
        )
    )
    observation = env.step(
        IncidentTriageAction(
            tool=ToolName.SUBMIT_RESOLUTION,
            decision=ResolutionDecision.DUPLICATE,
            canonical_ticket_id="BUG-873",
            evidence_ids=["BUG-873", "EML-771"],
            confidence=0.85,
        )
    )

    assert observation.done is True
    assert observation.final_score is not None
    assert observation.final_score >= 0.95


def test_post_done_step_is_noop_with_zero_reward() -> None:
    env = IncidentTriageEnvironment()
    env.reset(task_id="easy_obvious_duplicate")

    env.step(
        IncidentTriageAction(
            tool=ToolName.SUBMIT_RESOLUTION,
            decision=ResolutionDecision.NEW_ISSUE,
            canonical_ticket_id=None,
            evidence_ids=[],
            confidence=0.2,
        )
    )
    cumulative_before = env.state.cumulative_reward

    post_done = env.step(
        IncidentTriageAction(
            tool=ToolName.OPEN_TICKET,
            ticket_id="INC-1042",
            section=TicketSection.SUMMARY,
        )
    )

    assert post_done.done is True
    assert post_done.reward == 0.0
    assert post_done.reward_breakdown == {"post_done_noop": 0.0}
    assert post_done.last_action_error is not None
    assert "Episode already completed" in post_done.last_action_error
    assert env.state.cumulative_reward == cumulative_before


def test_timeout_sets_minimum_final_score() -> None:
    env = IncidentTriageEnvironment()
    observation = env.reset(task_id="easy_obvious_duplicate")

    for _ in range(observation.task.max_steps):
        observation = env.step(
            IncidentTriageAction(
                tool=ToolName.OPEN_TICKET,
                ticket_id="INC-1042",
                section=TicketSection.SUMMARY,
            )
        )

    assert observation.done is True
    assert observation.final_score == 0.01


def test_task_spec_rejects_duplicate_ticket_ids() -> None:
    payload = {
        "task_id": "duplicate-ticket-ids",
        "difficulty": "easy",
        "objective": "duplicate ticket id validation",
        "assigned_ticket_id": "INC-1",
        "expected_decision": "new_issue",
        "tickets": [
            _ticket_payload("INC-1"),
            _ticket_payload("INC-1"),
        ],
        "email_threads": [],
    }

    with pytest.raises(ValueError, match="duplicate ticket_id"):
        TaskSpec.from_dict(payload, dataset_file="unit-test.json")


def test_task_spec_rejects_duplicate_thread_ids() -> None:
    payload = {
        "task_id": "duplicate-thread-ids",
        "difficulty": "easy",
        "objective": "duplicate thread id validation",
        "assigned_ticket_id": "INC-1",
        "expected_decision": "new_issue",
        "tickets": [_ticket_payload("INC-1")],
        "email_threads": [
            _thread_payload("EML-1"),
            _thread_payload("EML-1"),
        ],
    }

    with pytest.raises(ValueError, match="duplicate thread_id"):
        TaskSpec.from_dict(payload, dataset_file="unit-test.json")


def _ticket_payload(ticket_id: str) -> dict[str, object]:
    return {
        "ticket_id": ticket_id,
        "title": f"title-{ticket_id}",
        "priority": "P2",
        "queue": "triage",
        "service": "svc",
        "summary": "summary",
    }


def _thread_payload(thread_id: str) -> dict[str, object]:
    return {
        "thread_id": thread_id,
        "subject": "subject",
        "participants": ["triage@corp"],
        "body": "body",
    }
