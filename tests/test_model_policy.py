from __future__ import annotations

from dataclasses import dataclass

from inference_runtime.model_policy import ModelPolicy
from models import ToolName
from server.incident_triage_environment import IncidentTriageEnvironment


@dataclass
class _FakeMessage:
    content: str


@dataclass
class _FakeChoice:
    message: _FakeMessage
    finish_reason: str


@dataclass
class _FakeCompletion:
    choices: list[_FakeChoice]


class _FakeCompletions:
    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self._responses = responses
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response_text, finish_reason = self._responses[len(self.calls) - 1]
        return _FakeCompletion(choices=[_FakeChoice(message=_FakeMessage(response_text), finish_reason=finish_reason)])


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    def __init__(self, responses: list[tuple[str, str]]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = _FakeChat(self.completions)

    def close(self) -> None:
        return None


def _initial_observation():
    env = IncidentTriageEnvironment()
    return env.reset(task_id="easy_obvious_duplicate")


def test_model_policy_uses_compact_prompt_after_first_failed_attempt() -> None:
    client = _FakeClient(
        responses=[
            ("", "length"),
            ('{"tool":"open_ticket","ticket_id":"INC-1042","section":"summary"}', "stop"),
        ]
    )
    policy = ModelPolicy(
        client=client,
        model_name="test-model",
        temperature=0.0,
        top_p=1.0,
        seed=42,
        max_tokens=512,
        debug=lambda _: None,
        label="test-model",
    )

    decision = policy.choose_action(_initial_observation())

    assert decision.action is not None
    assert decision.action.tool == ToolName.OPEN_TICKET
    assert decision.prompt_mode == "compact"
    assert len(client.completions.calls) == 2
    assert client.completions.calls[0]["top_p"] == 1.0
    assert client.completions.calls[0]["seed"] == 42
    assert client.completions.calls[0]["messages"][1]["content"].startswith("Observation:\n")
    assert client.completions.calls[1]["messages"][1]["content"].startswith(
        "Return one valid JSON action.\n"
    )


def test_model_policy_stops_after_compact_prompt_failure() -> None:
    client = _FakeClient(
        responses=[
            ("", "length"),
            ("", "length"),
        ]
    )
    policy = ModelPolicy(
        client=client,
        model_name="test-model",
        temperature=0.0,
        top_p=1.0,
        seed=42,
        max_tokens=512,
        debug=lambda _: None,
        label="test-model",
    )

    decision = policy.choose_action(_initial_observation())

    assert decision.action is None
    assert decision.prompt_mode == "compact"
    assert decision.error == "No JSON object found in model response."
    assert len(client.completions.calls) == 2
