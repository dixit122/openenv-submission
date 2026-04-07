"""Core incident triage environment implementation."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import EnvironmentMetadata

from action_rendering import render_action
from grading import (
    MIN_NORMALIZED_SCORE,
    grade_resolution,
    query_reward,
    rank_email_search,
    rank_ticket_search,
)
from models import (
    EmailThreadView,
    IncidentTriageAction,
    IncidentTriageObservation,
    IncidentTriageState,
    ResolutionDecision,
    SearchResult,
    TaskSummary,
    TicketHeader,
    TicketSection,
    TicketView,
    ToolName,
)
from task_bank import (
    DEFAULT_TASK_ID,
    TASK_IDS,
    EmailThreadRecord,
    TaskSpec,
    TicketRecord,
    get_task,
)


AVAILABLE_TOOLS = [tool.value for tool in ToolName]
AVAILABLE_SECTIONS = [section for section in TicketSection]
INVALID_ACTION_PENALTY = -0.08
REPEAT_ACTION_PENALTY = -0.03
DEFAULT_INSTRUCTIONS = (
    "Inspect the assigned Jira-style ticket section by section, read the current linked email "
    "thread, search historical tickets and historical email threads yourself, then submit one "
    "deterministic triage decision with supporting evidence."
)


@dataclass
class SessionData:
    task: TaskSpec
    opened_sections: dict[str, set[TicketSection]] = field(default_factory=dict)
    opened_email_thread_ids: set[str] = field(default_factory=set)
    discoverable_ticket_ids: set[str] = field(default_factory=set)
    discoverable_email_thread_ids: set[str] = field(default_factory=set)
    last_ticket_search_results: list[SearchResult] = field(default_factory=list)
    last_email_search_results: list[SearchResult] = field(default_factory=list)
    search_history: set[tuple[str, str]] = field(default_factory=set)
    action_history: list[str] = field(default_factory=list)
    last_action_error: str | None = None
    last_resolution_feedback: str | None = None
    final_score: float | None = None
    done: bool = False
    submitted_decision: ResolutionDecision | None = None
    cumulative_reward: float = 0.0


class IncidentTriageEnvironment(Environment):
    """Deterministic Jira + email incident triage environment."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._state = IncidentTriageState(episode_id=str(uuid4()), step_count=0)
        self._session = SessionData(task=get_task(DEFAULT_TASK_ID))

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="incident_triage_env",
            description=(
                "Dataset-backed enterprise incident triage environment with Jira-style tickets, "
                "current incident email context, historical search workflows, and programmatic grading."
            ),
            version="0.2.0",
            author="OpenAI Codex scaffold",
        )

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        task_id: str | None = None,
        **_: object,
    ) -> IncidentTriageObservation:
        del seed
        task = get_task(task_id or DEFAULT_TASK_ID)
        self._state = IncidentTriageState(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
            task_id=task.task_id,
        )
        self._session = SessionData(task=task)
        self._session.discoverable_ticket_ids = {task.assigned_ticket_id}
        return self._build_observation(reward=0.0, reward_breakdown={"reset": 0.0})

    def step(
        self,
        action: IncidentTriageAction,
        timeout_s: float | None = None,
        **_: object,
    ) -> IncidentTriageObservation:  # type: ignore[override]
        del timeout_s
        if self._session.done:
            error = "Episode already completed. Call reset() before taking more actions."
            self._state.last_action_error = error
            self._session.last_action_error = error
            self._state.done = True
            return self._build_observation(
                reward=0.0,
                error=error,
                reward_breakdown={"post_done_noop": 0.0},
            )

        self._state.step_count += 1
        reward = 0.0
        reward_breakdown: dict[str, float] = {}
        error: str | None = None

        try:
            if action.tool == ToolName.OPEN_TICKET:
                reward = self._handle_open_ticket(action)
                reward_breakdown["exploration"] = reward
            elif action.tool == ToolName.OPEN_EMAIL_THREAD:
                reward = self._handle_open_email_thread(action)
                reward_breakdown["evidence_review"] = reward
            elif action.tool == ToolName.SEARCH_TICKETS:
                reward = self._handle_ticket_search(action)
                reward_breakdown["search_quality"] = reward
            elif action.tool == ToolName.SEARCH_EMAIL_THREADS:
                reward = self._handle_email_search(action)
                reward_breakdown["search_quality"] = reward
            elif action.tool == ToolName.SUBMIT_RESOLUTION:
                reward_breakdown = self._handle_submit_resolution(action)
                reward = reward_breakdown["final_reward"]
            else:  # pragma: no cover
                raise ValueError(f"Unsupported tool '{action.tool}'.")
        except ValueError as exc:
            error = str(exc)
            reward = INVALID_ACTION_PENALTY
            reward_breakdown = {"invalid_action": reward}

        if not self._session.done and self._state.step_count >= self._session.task.max_steps:
            self._session.done = True
            timeout_penalty = -0.1
            reward += timeout_penalty
            reward_breakdown["timeout_penalty"] = timeout_penalty
            if self._session.final_score is None:
                self._session.final_score = MIN_NORMALIZED_SCORE
            if self._session.last_resolution_feedback is None:
                self._session.last_resolution_feedback = (
                    "Episode ended at the step budget before a resolution was submitted."
                )

        reward = round(max(-0.25, min(reward, 1.0)), 3)
        self._session.cumulative_reward = round(self._session.cumulative_reward + reward, 3)
        self._state.cumulative_reward = self._session.cumulative_reward
        self._state.done = self._session.done
        self._state.last_action_error = error

        self._session.action_history.append(self._render_action(action))
        self._session.last_action_error = error

        return self._build_observation(reward=reward, reward_breakdown=reward_breakdown, error=error)

    @property
    def state(self) -> IncidentTriageState:
        self._state.opened_sections = {
            ticket_id: sorted(sections, key=lambda section: section.value)
            for ticket_id, sections in sorted(self._session.opened_sections.items())
        }
        self._state.opened_email_thread_ids = sorted(self._session.opened_email_thread_ids)
        self._state.submitted_decision = self._session.submitted_decision
        self._state.done = self._session.done
        self._state.cumulative_reward = self._session.cumulative_reward
        self._state.last_action_error = self._session.last_action_error
        return self._state

    def _handle_open_ticket(self, action: IncidentTriageAction) -> float:
        assert action.ticket_id is not None
        assert action.section is not None
        self._ensure_ticket_discoverable(action.ticket_id)
        ticket = self._get_ticket(action.ticket_id)

        opened = self._session.opened_sections.setdefault(ticket.ticket_id, set())
        if action.section in opened:
            return REPEAT_ACTION_PENALTY

        opened.add(action.section)
        if (
            ticket.ticket_id == self._session.task.assigned_ticket_id
            and action.section == TicketSection.LINKED_EMAILS
        ):
            self._session.discoverable_email_thread_ids.update(ticket.linked_email_thread_ids)

        reward = 0.05 if ticket.ticket_id == self._session.task.assigned_ticket_id else 0.03
        if action.section in {TicketSection.ERROR_MESSAGE, TicketSection.ERROR_SIGNATURE}:
            reward += 0.03
        if action.section == TicketSection.LINKED_EMAILS and ticket.linked_email_thread_ids:
            reward += 0.04
        return round(min(reward, 0.14), 3)

    def _handle_open_email_thread(self, action: IncidentTriageAction) -> float:
        assert action.thread_id is not None
        self._ensure_email_thread_discoverable(action.thread_id)
        self._get_email_thread(action.thread_id)
        if action.thread_id in self._session.opened_email_thread_ids:
            return REPEAT_ACTION_PENALTY

        self._session.opened_email_thread_ids.add(action.thread_id)
        return 0.05

    def _handle_ticket_search(self, action: IncidentTriageAction) -> float:
        assert action.query is not None
        search_key = ("ticket", action.query.strip().lower())
        self._session.last_ticket_search_results = rank_ticket_search(
            self._session.task,
            action.query,
            action.top_k,
        )
        self._session.discoverable_ticket_ids.update(
            result.result_id
            for result in self._session.last_ticket_search_results
            if result.result_type == "ticket"
        )
        reward = query_reward(self._session.last_ticket_search_results)
        if search_key in self._session.search_history:
            reward += REPEAT_ACTION_PENALTY
        else:
            self._session.search_history.add(search_key)
        return round(reward, 3)

    def _handle_email_search(self, action: IncidentTriageAction) -> float:
        assert action.query is not None
        search_key = ("email", action.query.strip().lower())
        self._session.last_email_search_results = rank_email_search(
            self._session.task,
            action.query,
            action.top_k,
        )
        self._session.discoverable_email_thread_ids.update(
            result.result_id
            for result in self._session.last_email_search_results
            if result.result_type == "email_thread"
        )
        reward = query_reward(self._session.last_email_search_results)
        if search_key in self._session.search_history:
            reward += REPEAT_ACTION_PENALTY
        else:
            self._session.search_history.add(search_key)
        return round(reward, 3)

    def _handle_submit_resolution(self, action: IncidentTriageAction) -> dict[str, float]:
        assert action.decision is not None
        assert action.confidence is not None
        grade = grade_resolution(
            self._session.task,
            action.decision,
            action.canonical_ticket_id,
            action.evidence_ids,
            action.confidence,
            step_count=self._state.step_count,
        )
        self._session.done = True
        self._session.submitted_decision = action.decision
        self._session.final_score = grade.normalized_score
        self._session.last_resolution_feedback = grade.feedback
        breakdown = dict(grade.breakdown)
        breakdown["final_reward"] = grade.reward
        return breakdown

    def _build_observation(
        self,
        reward: float,
        reward_breakdown: dict[str, float],
        error: str | None = None,
    ) -> IncidentTriageObservation:
        task = self._session.task
        return IncidentTriageObservation(
            done=self._session.done,
            reward=reward,
            metadata={
                "task_catalog": list(TASK_IDS),
                "dataset_file": task.dataset_file,
                "cumulative_reward": self._session.cumulative_reward,
            },
            task=TaskSummary(
                task_id=task.task_id,
                difficulty=task.difficulty,
                objective=task.objective,
                assigned_ticket=self._to_ticket_header(task.assigned_ticket),
                max_steps=task.max_steps,
            ),
            instructions=DEFAULT_INSTRUCTIONS,
            available_tools=AVAILABLE_TOOLS,
            available_sections=AVAILABLE_SECTIONS,
            opened_tickets=self._opened_tickets_view(),
            opened_sections={
                ticket_id: sorted(sections, key=lambda section: section.value)
                for ticket_id, sections in sorted(self._session.opened_sections.items())
            },
            ticket_search_results=self._session.last_ticket_search_results,
            email_search_results=self._session.last_email_search_results,
            opened_email_threads=self._opened_email_threads_view(),
            opened_email_thread_ids=sorted(self._session.opened_email_thread_ids),
            action_history=self._session.action_history[-10:],
            reward_breakdown=reward_breakdown,
            last_action_error=error,
            last_resolution_feedback=self._session.last_resolution_feedback,
            final_score=self._session.final_score,
        )

    def _opened_tickets_view(self) -> list[TicketView]:
        ordered_ticket_ids = [self._session.task.assigned_ticket_id] + sorted(
            ticket_id
            for ticket_id in self._session.opened_sections
            if ticket_id != self._session.task.assigned_ticket_id
        )
        views: list[TicketView] = []
        for ticket_id in ordered_ticket_ids:
            sections = self._session.opened_sections.get(ticket_id)
            if not sections:
                continue
            record = self._get_ticket(ticket_id)
            views.append(self._to_ticket_view(record, sections))
        return views

    def _opened_email_threads_view(self) -> list[EmailThreadView]:
        return [
            self._to_email_view(self._get_email_thread(thread_id))
            for thread_id in sorted(self._session.opened_email_thread_ids)
        ]

    def _to_ticket_header(self, record: TicketRecord) -> TicketHeader:
        return TicketHeader(
            ticket_id=record.ticket_id,
            title=record.title,
            priority=record.priority,
            queue=record.queue,
            service=record.service,
        )

    def _to_ticket_view(self, record: TicketRecord, opened_sections: set[TicketSection]) -> TicketView:
        return TicketView(
            header=self._to_ticket_header(record),
            summary=record.summary if TicketSection.SUMMARY in opened_sections else None,
            metadata_details=(
                dict(record.metadata_details) if TicketSection.METADATA in opened_sections else {}
            ),
            error_message=(
                record.error_message if TicketSection.ERROR_MESSAGE in opened_sections else None
            ),
            error_signature=(
                record.error_signature if TicketSection.ERROR_SIGNATURE in opened_sections else None
            ),
            stack_trace=record.stack_trace if TicketSection.STACK_TRACE in opened_sections else None,
            logs=record.logs if TicketSection.LOGS in opened_sections else None,
            linked_email_thread_ids=(
                list(record.linked_email_thread_ids)
                if TicketSection.LINKED_EMAILS in opened_sections
                else []
            ),
            is_assigned_ticket=record.ticket_id == self._session.task.assigned_ticket_id,
        )

    def _to_email_view(self, record: EmailThreadRecord) -> EmailThreadView:
        return EmailThreadView(
            thread_id=record.thread_id,
            subject=record.subject,
            participants=list(record.participants),
            body=record.body,
            labels=list(record.labels),
        )

    def _get_ticket(self, ticket_id: str) -> TicketRecord:
        try:
            return self._session.task.tickets[ticket_id]
        except KeyError as exc:
            raise ValueError(f"Unknown ticket_id '{ticket_id}' for task '{self._session.task.task_id}'.") from exc

    def _ensure_ticket_discoverable(self, ticket_id: str) -> None:
        if ticket_id in self._session.discoverable_ticket_ids:
            return
        raise ValueError(
            f"ticket_id '{ticket_id}' is not discoverable yet. Use search_tickets first."
        )

    def _get_email_thread(self, thread_id: str) -> EmailThreadRecord:
        try:
            return self._session.task.email_threads[thread_id]
        except KeyError as exc:
            raise ValueError(
                f"Unknown thread_id '{thread_id}' for task '{self._session.task.task_id}'."
            ) from exc

    def _ensure_email_thread_discoverable(self, thread_id: str) -> None:
        if thread_id in self._session.discoverable_email_thread_ids:
            return
        raise ValueError(
            f"thread_id '{thread_id}' is not discoverable yet. Open linked_emails on the assigned ticket or use search_email_threads first."
        )

    def _render_action(self, action: IncidentTriageAction) -> str:
        return render_action(action)
