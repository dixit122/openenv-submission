"""LLM-driven policy that chooses every environment action."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from openai import OpenAI
from pydantic import ValidationError

from .action_validation import (
    extract_first_json,
    normalize_model_action_payload,
    validate_candidate_action,
)
from .config import InferenceConfig
from .observation import build_action_hints, remaining_steps
from .telemetry import PolicyDecision
from models import IncidentTriageAction

MODEL_ACTION_SYSTEM_PROMPT = textwrap.dedent(
    """
    You are controlling an incident triage environment.
    Return exactly one JSON object describing the single best next action.

    Allowed tools:
    - open_ticket
    - open_email_thread
    - search_tickets
    - search_email_threads
    - submit_resolution

    Output requirements:
    - Return JSON only. Do not include markdown or commentary.
    - Use the key `tool`.
    - Use only ticket ids, thread ids, and sections visible in the observation.
    - Prefer the smallest next action that either gathers missing evidence or completes the task.
    - Respect the remaining step budget.

    Valid examples:
    {"tool":"open_ticket","ticket_id":"INC-1000","section":"summary"}
    {"tool":"search_tickets","query":"locale regression reranker v3","top_k":3}
    {"tool":"open_email_thread","thread_id":"EML-1000"}
    {"tool":"submit_resolution","decision":"duplicate","canonical_ticket_id":"BUG-100","evidence_ids":["BUG-100","EML-1000"],"confidence":0.82}
    """
).strip()
@dataclass(slots=True)
class ModelPolicy:
    """Policy wrapper around the OpenAI-compatible chat completion API."""

    client: OpenAI
    model_name: str
    temperature: float
    top_p: float
    seed: int
    max_tokens: int
    debug: Callable[[str], None]
    label: str

    @classmethod
    def from_config(cls, config: InferenceConfig, debug: Callable[[str], None]) -> "ModelPolicy":
        if not config.api_key:
            raise ValueError("Model flow requires HF_TOKEN or API_KEY.")

        client = OpenAI(
            api_key=config.api_key,
            base_url=config.api_base_url,
            max_retries=3,
            timeout=120.0,
            http_client=httpx.Client(verify=False, follow_redirects=True),
        )
        return cls(
            client=client,
            model_name=config.model_name,
            temperature=config.model_temperature,
            top_p=config.model_top_p,
            seed=config.model_seed,
            max_tokens=config.model_max_tokens,
            debug=debug,
            label=config.model_name,
        )

    def choose_action(self, observation) -> PolicyDecision:
        action_hints = build_action_hints(observation)
        last_error: str | None = None
        last_response: str | None = None
        last_prompt_mode: str | None = None

        prompt_attempts = (
            ("full", self.build_prompt),
            ("compact", self.build_compact_prompt),
        )

        for prompt_mode, prompt_builder in prompt_attempts:
            prompt = prompt_builder(observation, action_hints, last_error)
            try:
                completion = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": MODEL_ACTION_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self.temperature,
                    top_p=self.top_p,
                    seed=self.seed,
                    max_tokens=self.max_tokens,
                    stream=False,
                )
            except Exception as exc:
                last_error = f"Model request failed: {exc}"
                self.debug(last_error)
                last_prompt_mode = prompt_mode
                continue

            finish_reason = getattr(completion.choices[0], "finish_reason", None)
            raw_response = (completion.choices[0].message.content or "").strip()
            last_response = raw_response
            last_prompt_mode = prompt_mode
            self.debug(f"{prompt_mode} prompt finish_reason: {finish_reason}")
            self.debug(f"model raw action response: {raw_response}")

            try:
                payload = extract_first_json(raw_response)
                normalized_payload = normalize_model_action_payload(payload, action_hints)
                self.debug(f"model parsed action payload: {json.dumps(payload, sort_keys=True)}")
                self.debug(
                    f"model normalized action payload: {json.dumps(normalized_payload, sort_keys=True)}"
                )
                action = IncidentTriageAction.model_validate(normalized_payload)
            except (ValueError, ValidationError, json.JSONDecodeError) as exc:
                last_error = str(exc)
                self.debug(f"model action parsing failed: {last_error}")
                continue

            validation_error = validate_candidate_action(action, observation, action_hints)
            if validation_error is None:
                return PolicyDecision(
                    action=action,
                    model_response=raw_response,
                    prompt_mode=prompt_mode,
                )

            last_error = validation_error
            self.debug(f"model action rejected: {validation_error}")

        return PolicyDecision(
            action=None,
            model_response=last_response,
            prompt_mode=last_prompt_mode,
            error=last_error or "Model did not produce a valid action.",
        )

    def build_prompt(self, observation, action_hints, error_feedback: str | None = None) -> str:
        assigned_ticket = next(
            (ticket for ticket in observation.opened_tickets if ticket.is_assigned_ticket),
            None,
        )
        context = {
            "task": {
                "task_id": observation.task.task_id,
                "objective": observation.task.objective,
                "assigned_ticket": observation.task.assigned_ticket.model_dump(mode="json"),
                "max_steps": observation.task.max_steps,
                "current_step": len(observation.action_history) + 1,
                "remaining_steps": remaining_steps(observation),
            },
            "instructions": observation.instructions,
            "available_tools": observation.available_tools,
            "assigned_ticket_view": (
                assigned_ticket.model_dump(mode="json", exclude_none=True) if assigned_ticket is not None else None
            ),
            "opened_tickets": [
                ticket.model_dump(mode="json", exclude_none=True) for ticket in observation.opened_tickets
            ],
            "ticket_search_results": [
                result.model_dump(mode="json", exclude_none=True) for result in observation.ticket_search_results
            ],
            "email_search_results": [
                result.model_dump(mode="json", exclude_none=True) for result in observation.email_search_results
            ],
            "opened_email_threads": [
                thread.model_dump(mode="json", exclude_none=True) for thread in observation.opened_email_threads
            ],
            "recent_action_history": observation.action_history,
            "last_action_error": observation.last_action_error,
            "allowed_action_hints": action_hints.as_prompt_payload(),
        }
        prompt = "Observation:\n" + json.dumps(context, indent=2, sort_keys=True)
        if error_feedback:
            prompt += "\n\nPrevious attempt was invalid:\n" + error_feedback
        return prompt

    def build_compact_prompt(self, observation, action_hints, error_feedback: str | None = None) -> str:
        assigned_ticket = observation.task.assigned_ticket
        compact_context = {
            "task_id": observation.task.task_id,
            "objective": observation.task.objective,
            "step": len(observation.action_history) + 1,
            "remaining_steps": remaining_steps(observation),
            "assigned_ticket_id": assigned_ticket.ticket_id,
            "assigned_title": assigned_ticket.title,
            "ticket_search_results": [
                {"id": result.result_id, "relevance": result.relevance, "title": result.title}
                for result in observation.ticket_search_results[:3]
            ],
            "email_search_results": [
                {"id": result.result_id, "relevance": result.relevance, "title": result.title}
                for result in observation.email_search_results[:3]
            ],
            "opened_ticket_ids": [ticket.header.ticket_id for ticket in observation.opened_tickets],
            "opened_email_thread_ids": observation.opened_email_thread_ids,
            "action_history": observation.action_history,
            "allowed_action_hints": action_hints.as_prompt_payload(),
        }
        prompt = "Return one valid JSON action.\n" + json.dumps(compact_context, sort_keys=True)
        if error_feedback:
            prompt += "\nPrevious attempt was invalid: " + error_feedback
        return prompt

    def close(self) -> None:
        self.client.close()
