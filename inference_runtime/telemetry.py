"""Console logging, debug logging, and structured report writing."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from models import IncidentTriageAction


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """A policy's proposed next action plus optional debug metadata."""

    action: IncidentTriageAction | None
    model_response: str | None = None
    prompt_mode: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class StepTrace:
    """A single environment step recorded for optional reporting."""

    step: int
    action: str
    reward: float
    done: bool
    error: str | None
    model_response: str | None = None
    prompt_mode: str | None = None


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    """A single completed episode with optional per-step debug traces."""

    task_id: str
    flow_mode: str
    model_label: str
    success: bool
    steps: int
    score: float
    rewards: list[float]
    cumulative_reward: float
    last_error: str | None
    final_action: str | None
    grading_feedback: str | None
    final_model_response: str | None
    termination_reason: str | None
    step_traces: list[StepTrace] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_csv_row(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "flow_mode": self.flow_mode,
            "model_label": self.model_label,
            "success": str(self.success).lower(),
            "steps": str(self.steps),
            "score": f"{self.score:.2f}",
            "cumulative_reward": f"{self.cumulative_reward:.3f}",
            "rewards": ",".join(f"{reward:.2f}" for reward in self.rewards),
            "final_action": self.final_action or "",
            "final_model_response": self.final_model_response or "",
            "grading_feedback": self.grading_feedback or "",
            "last_error": self.last_error or "",
            "termination_reason": self.termination_reason or "",
        }


@dataclass(frozen=True, slots=True)
class DebugLogger:
    """Lightweight stderr logger that never contaminates required stdout output."""

    enabled: bool = False

    def log(self, message: str) -> None:
        if self.enabled:
            print(f"[DEBUG] {message}", file=sys.stderr, flush=True)


@dataclass(slots=True)
class RunReporter:
    """Optional episode reporter for debugging and offline analysis."""

    output_path: Path | None
    episodes: list[EpisodeTrace] = field(default_factory=list)

    def record(self, episode: EpisodeTrace) -> None:
        if self.output_path is not None:
            self.episodes.append(episode)

    def write(self) -> None:
        if self.output_path is None:
            return

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.suffix.lower() == ".csv":
            self._write_csv()
            return

        payload = {"episodes": [episode.to_dict() for episode in self.episodes]}
        self.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _write_csv(self) -> None:
        fieldnames = [
            "task_id",
            "flow_mode",
            "model_label",
            "success",
            "steps",
            "score",
            "cumulative_reward",
            "rewards",
            "final_action",
            "final_model_response",
            "grading_feedback",
            "last_error",
            "termination_reason",
        ]
        with self.output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for episode in self.episodes:
                writer.writerow(episode.to_csv_row())


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: str | None) -> None:
    error_value = error if error else "null"
    done_value = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_value} error={error_value}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    rewards_value = ",".join(f"{reward:.2f}" for reward in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_value}",
        flush=True,
    )
