"""Dataset-backed task loading for the incident triage environment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, TypeVar

from models import Difficulty, ResolutionDecision


DATASET_DIR = Path(__file__).resolve().parent / "data" / "tasks"
RecordT = TypeVar("RecordT")


@dataclass(frozen=True)
class TicketRecord:
    ticket_id: str
    title: str
    priority: str
    queue: str
    service: str
    summary: str
    metadata_details: dict[str, str]
    error_message: str
    error_signature: str
    stack_trace: str
    logs: str
    linked_email_thread_ids: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "TicketRecord":
        return cls(
            ticket_id=str(payload["ticket_id"]),
            title=str(payload["title"]),
            priority=str(payload["priority"]),
            queue=str(payload["queue"]),
            service=str(payload["service"]),
            summary=str(payload["summary"]),
            metadata_details={
                str(key): str(value)
                for key, value in dict(payload.get("metadata_details", {})).items()
            },
            error_message=str(payload.get("error_message", "Unavailable")),
            error_signature=str(payload.get("error_signature", "Unknown")),
            stack_trace=str(payload.get("stack_trace", "Unavailable")),
            logs=str(payload.get("logs", "Unavailable")),
            linked_email_thread_ids=tuple(payload.get("linked_email_thread_ids", [])),
        )

    def search_blob(self) -> str:
        parts = [
            self.ticket_id,
            self.title,
            self.service,
            self.summary,
            self.error_message,
            self.error_signature,
            self.stack_trace,
            self.logs,
            " ".join(f"{key} {value}" for key, value in self.metadata_details.items()),
            " ".join(self.linked_email_thread_ids),
        ]
        return "\n".join(part for part in parts if part)


@dataclass(frozen=True)
class EmailThreadRecord:
    thread_id: str
    subject: str
    participants: tuple[str, ...]
    body: str
    labels: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "EmailThreadRecord":
        return cls(
            thread_id=str(payload["thread_id"]),
            subject=str(payload["subject"]),
            participants=tuple(str(item) for item in payload.get("participants", [])),
            body=str(payload["body"]),
            labels=tuple(str(item) for item in payload.get("labels", [])),
        )

    def search_blob(self) -> str:
        return "\n".join(
            [
                self.thread_id,
                self.subject,
                " ".join(self.participants),
                self.body,
                " ".join(self.labels),
            ]
        )


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    difficulty: Difficulty
    objective: str
    assigned_ticket_id: str
    tickets: dict[str, TicketRecord]
    email_threads: dict[str, EmailThreadRecord]
    expected_decision: ResolutionDecision
    canonical_ticket_id: str | None
    required_evidence_ids: frozenset[str]
    max_steps: int = 10
    expected_confidence: float = 0.85
    dataset_file: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, object], dataset_file: str) -> "TaskSpec":
        raw_tickets = [TicketRecord.from_dict(item) for item in payload.get("tickets", [])]
        raw_email_threads = [
            EmailThreadRecord.from_dict(item) for item in payload.get("email_threads", [])
        ]
        tickets = _to_unique_dict(
            raw_tickets,
            id_getter=lambda record: record.ticket_id,
            record_label="ticket_id",
            task_id=str(payload.get("task_id", "unknown")),
            dataset_file=dataset_file,
        )
        email_threads = _to_unique_dict(
            raw_email_threads,
            id_getter=lambda record: record.thread_id,
            record_label="thread_id",
            task_id=str(payload.get("task_id", "unknown")),
            dataset_file=dataset_file,
        )
        task = cls(
            task_id=str(payload["task_id"]),
            difficulty=Difficulty(str(payload["difficulty"])),
            objective=str(payload["objective"]),
            assigned_ticket_id=str(payload["assigned_ticket_id"]),
            tickets=tickets,
            email_threads=email_threads,
            expected_decision=ResolutionDecision(str(payload["expected_decision"])),
            canonical_ticket_id=(
                str(payload["canonical_ticket_id"])
                if payload.get("canonical_ticket_id") is not None
                else None
            ),
            required_evidence_ids=frozenset(
                str(item) for item in payload.get("required_evidence_ids", [])
            ),
            max_steps=int(payload.get("max_steps", 10)),
            expected_confidence=float(payload.get("expected_confidence", 0.85)),
            dataset_file=dataset_file,
        )
        task.validate()
        return task

    def validate(self) -> None:
        if self.assigned_ticket_id not in self.tickets:
            raise ValueError(
                f"Task '{self.task_id}' references unknown assigned_ticket_id '{self.assigned_ticket_id}'."
            )
        if self.canonical_ticket_id is not None and self.canonical_ticket_id not in self.tickets:
            raise ValueError(
                f"Task '{self.task_id}' references unknown canonical_ticket_id '{self.canonical_ticket_id}'."
            )
        linked_email_ids = set(self.assigned_ticket.linked_email_thread_ids)
        unknown_linked_ids = linked_email_ids - set(self.email_threads)
        if unknown_linked_ids:
            raise ValueError(
                f"Task '{self.task_id}' links unknown email threads: {sorted(unknown_linked_ids)}"
            )
        known_ids = set(self.tickets) | set(self.email_threads)
        missing_evidence = set(self.required_evidence_ids) - known_ids
        if missing_evidence:
            raise ValueError(
                f"Task '{self.task_id}' references unknown required evidence ids: {sorted(missing_evidence)}"
            )

    @property
    def assigned_ticket(self) -> TicketRecord:
        return self.tickets[self.assigned_ticket_id]

    @property
    def searchable_tickets(self) -> Iterable[TicketRecord]:
        return tuple(
            record for ticket_id, record in self.tickets.items() if ticket_id != self.assigned_ticket_id
        )

    @property
    def searchable_email_threads(self) -> Iterable[EmailThreadRecord]:
        linked_ids = set(self.assigned_ticket.linked_email_thread_ids)
        return tuple(
            record
            for thread_id, record in self.email_threads.items()
            if thread_id not in linked_ids
        )


@lru_cache(maxsize=1)
def load_task_bank() -> dict[str, TaskSpec]:
    tasks: dict[str, TaskSpec] = {}
    for path in sorted(DATASET_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        task = TaskSpec.from_dict(payload, dataset_file=path.name)
        if task.task_id in tasks:
            raise ValueError(f"Duplicate task_id '{task.task_id}' in dataset.")
        tasks[task.task_id] = task

    if not tasks:
        raise RuntimeError(f"No task files found under {DATASET_DIR}")
    return tasks


def get_task(task_id: str) -> TaskSpec:
    tasks = load_task_bank()
    try:
        return tasks[task_id]
    except KeyError as exc:
        known = ", ".join(tasks)
        raise KeyError(f"Unknown task_id '{task_id}'. Known tasks: {known}") from exc


def list_task_ids() -> tuple[str, ...]:
    return tuple(load_task_bank().keys())


def _to_unique_dict(
    records: list[RecordT],
    *,
    id_getter,
    record_label: str,
    task_id: str,
    dataset_file: str,
) -> dict[str, RecordT]:
    seen_ids: set[str] = set()
    duplicates: set[str] = set()
    mapped: dict[str, RecordT] = {}

    for record in records:
        record_id = str(id_getter(record))
        if record_id in seen_ids:
            duplicates.add(record_id)
            continue
        seen_ids.add(record_id)
        mapped[record_id] = record

    if duplicates:
        duplicate_list = ", ".join(sorted(duplicates))
        raise ValueError(
            f"Task '{task_id}' in '{dataset_file}' has duplicate {record_label} values: {duplicate_list}"
        )

    return mapped


TASKS = load_task_bank()
TASK_IDS = tuple(TASKS.keys())
DEFAULT_TASK_ID = TASK_IDS[0]
DEFAULT_INFERENCE_TASK_IDS = (
    "easy_obvious_duplicate",
    "medium_missing_artifacts",
    "hard_regression_not_duplicate",
)


def _validate_default_inference_task_ids() -> None:
    missing_task_ids = set(DEFAULT_INFERENCE_TASK_IDS) - set(TASKS)
    if missing_task_ids:
        missing = ", ".join(sorted(missing_task_ids))
        raise RuntimeError(f"Default inference tasks are missing from the dataset: {missing}")

    expected_difficulties = {Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD}
    actual_difficulties = {TASKS[task_id].difficulty for task_id in DEFAULT_INFERENCE_TASK_IDS}
    if actual_difficulties != expected_difficulties:
        actual = ", ".join(sorted(difficulty.value for difficulty in actual_difficulties))
        raise RuntimeError(
            "Default inference tasks must contain exactly one easy, one medium, and one hard task. "
            f"Got difficulties: {actual}"
        )


_validate_default_inference_task_ids()
