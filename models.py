"""Public OpenEnv models for the incident triage environment."""

from __future__ import annotations

from enum import Enum

from openenv.core.env_server.types import Action, Observation, State
from pydantic import BaseModel, Field, model_validator


class Difficulty(str, Enum):
    """Hackathon task difficulty tiers."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class ToolName(str, Enum):
    """Supported environment tools."""

    OPEN_TICKET = "open_ticket"
    OPEN_EMAIL_THREAD = "open_email_thread"
    SEARCH_TICKETS = "search_tickets"
    SEARCH_EMAIL_THREADS = "search_email_threads"
    SUBMIT_RESOLUTION = "submit_resolution"


class TicketSection(str, Enum):
    """Incrementally readable Jira-like ticket sections."""

    SUMMARY = "summary"
    METADATA = "metadata"
    ERROR_MESSAGE = "error_message"
    ERROR_SIGNATURE = "error_signature"
    STACK_TRACE = "stack_trace"
    LOGS = "logs"
    LINKED_EMAILS = "linked_emails"


class ResolutionDecision(str, Enum):
    """Final triage outcomes."""

    DUPLICATE = "duplicate"
    NEW_ISSUE = "new_issue"
    MISROUTED = "misrouted"
    NEEDS_MORE_INFO = "needs_more_info"


class TicketHeader(BaseModel):
    """Stable ticket identity shown to the agent before full expansion."""

    ticket_id: str = Field(..., description="Unique Jira-style ticket identifier")
    title: str = Field(..., description="Ticket title")
    priority: str = Field(..., description="Ticket priority")
    queue: str = Field(..., description="Owning support queue")
    service: str = Field(..., description="Impacted service or subsystem")


class TicketView(BaseModel):
    """Partial ticket view assembled from opened sections."""

    header: TicketHeader
    summary: str | None = Field(default=None, description="Expanded summary text")
    metadata_details: dict[str, str] = Field(
        default_factory=dict,
        description="Structured metadata fields when the metadata section has been opened",
    )
    error_message: str | None = Field(
        default=None,
        description="Primary end-user or service-facing error message",
    )
    error_signature: str | None = Field(
        default=None,
        description="Canonical error signature extracted from logs or stack traces",
    )
    stack_trace: str | None = Field(default=None, description="Representative stack trace")
    logs: str | None = Field(default=None, description="Relevant log excerpt")
    linked_email_thread_ids: list[str] = Field(
        default_factory=list,
        description="Email thread ids linked from the Jira ticket",
    )
    is_assigned_ticket: bool = Field(
        default=False,
        description="Whether this ticket is the initially assigned ticket",
    )


class SearchResult(BaseModel):
    """Normalized search result for tickets and email threads."""

    result_id: str = Field(..., description="Ticket id or email thread id")
    result_type: str = Field(..., description="Result domain: ticket or email_thread")
    title: str = Field(..., description="Human-readable title")
    snippet: str = Field(..., description="Excerpt explaining why the result matched")
    relevance: float = Field(..., ge=0.0, le=1.0, description="Deterministic relevance score")


class EmailThreadView(BaseModel):
    """Normalized email thread content."""

    thread_id: str = Field(..., description="Unique email thread identifier")
    subject: str = Field(..., description="Email subject")
    participants: list[str] = Field(default_factory=list, description="Thread participants")
    body: str = Field(..., description="Flattened thread body")
    labels: list[str] = Field(default_factory=list, description="Mailbox tags or labels")


class TaskSummary(BaseModel):
    """Task metadata surfaced on reset."""

    task_id: str = Field(..., description="Stable task identifier")
    difficulty: Difficulty = Field(..., description="Difficulty tier")
    objective: str = Field(..., description="Task objective shown to the agent")
    assigned_ticket: TicketHeader = Field(..., description="Assigned ticket header")
    max_steps: int = Field(..., ge=1, description="Episode step budget")


class IncidentTriageAction(Action):
    """Single typed action model covering the supported tool calls."""

    tool: ToolName = Field(..., description="Tool to execute")
    ticket_id: str | None = Field(default=None, description="Ticket id for open_ticket")
    section: TicketSection | None = Field(
        default=None,
        description="Ticket section for open_ticket",
    )
    thread_id: str | None = Field(default=None, description="Email thread id for open_email_thread")
    query: str | None = Field(default=None, description="Search query for search actions")
    top_k: int = Field(default=3, ge=1, le=10, description="Maximum number of search results")
    decision: ResolutionDecision | None = Field(
        default=None,
        description="Final classification for submit_resolution",
    )
    canonical_ticket_id: str | None = Field(
        default=None,
        description="Canonical duplicate ticket id when decision=duplicate",
    )
    evidence_ids: list[str] = Field(
        default_factory=list,
        description="Ticket or email ids supporting the submitted decision",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Agent confidence in the submitted decision",
    )

    @model_validator(mode="after")
    def validate_payload(self) -> "IncidentTriageAction":
        if self.tool == ToolName.OPEN_TICKET:
            if not self.ticket_id or self.section is None:
                raise ValueError("open_ticket requires ticket_id and section")
        elif self.tool == ToolName.OPEN_EMAIL_THREAD:
            if not self.thread_id:
                raise ValueError("open_email_thread requires thread_id")
        elif self.tool in {ToolName.SEARCH_TICKETS, ToolName.SEARCH_EMAIL_THREADS}:
            if not self.query or not self.query.strip():
                raise ValueError(f"{self.tool.value} requires a non-empty query")
        elif self.tool == ToolName.SUBMIT_RESOLUTION:
            if self.decision is None:
                raise ValueError("submit_resolution requires decision")
            if self.decision == ResolutionDecision.DUPLICATE and not self.canonical_ticket_id:
                raise ValueError(
                    "submit_resolution with decision=duplicate requires canonical_ticket_id"
                )
            if self.confidence is None:
                raise ValueError("submit_resolution requires confidence")
        return self


class IncidentTriageObservation(Observation):
    """Full observation returned after reset and each step."""

    task: TaskSummary
    instructions: str = Field(..., description="Task instructions for the agent")
    available_tools: list[str] = Field(default_factory=list)
    available_sections: list[TicketSection] = Field(default_factory=list)
    opened_tickets: list[TicketView] = Field(default_factory=list)
    opened_sections: dict[str, list[TicketSection]] = Field(default_factory=dict)
    ticket_search_results: list[SearchResult] = Field(default_factory=list)
    email_search_results: list[SearchResult] = Field(default_factory=list)
    opened_email_threads: list[EmailThreadView] = Field(default_factory=list)
    opened_email_thread_ids: list[str] = Field(default_factory=list)
    action_history: list[str] = Field(default_factory=list)
    reward_breakdown: dict[str, float] = Field(default_factory=dict)
    last_action_error: str | None = Field(default=None)
    last_resolution_feedback: str | None = Field(default=None)
    final_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Deterministic grader score on the terminal step, normalized to the [0.01, 0.99] range",
    )


class IncidentTriageState(State):
    """Serializable state exposed via `/state`."""

    task_id: str | None = Field(default=None)
    opened_sections: dict[str, list[TicketSection]] = Field(default_factory=dict)
    opened_email_thread_ids: list[str] = Field(default_factory=list)
    done: bool = Field(default=False)
    submitted_decision: ResolutionDecision | None = Field(default=None)
    cumulative_reward: float = Field(default=0.0)
    last_action_error: str | None = Field(default=None)
