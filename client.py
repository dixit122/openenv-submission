"""OpenEnv client for the incident triage environment."""

from __future__ import annotations

from typing import Any

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from models import IncidentTriageAction, IncidentTriageObservation, IncidentTriageState


class IncidentTriageEnv(
    EnvClient[IncidentTriageAction, IncidentTriageObservation, IncidentTriageState]
):
    """Typed OpenEnv client for the incident triage environment."""

    def _step_payload(self, action: IncidentTriageAction) -> dict[str, Any]:
        return action.model_dump(mode="json", exclude_none=True)

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[IncidentTriageObservation]:
        observation = IncidentTriageObservation.model_validate(payload.get("observation", {}))
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict[str, Any]) -> IncidentTriageState:
        return IncidentTriageState.model_validate(payload)
