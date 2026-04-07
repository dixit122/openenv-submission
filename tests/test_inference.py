import json
import os
import re
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from inference_runtime.config import (
    DEFAULT_API_BASE_URL,
    FlowMode,
    load_config,
)
from inference_runtime.hardcoded_policy import HardcodedPolicy
from inference_runtime.observation import remaining_steps
from inference_runtime.runner import choose_tasks
from models import Difficulty
from server.incident_triage_environment import IncidentTriageEnvironment
from task_bank import DEFAULT_INFERENCE_TASK_IDS, TASK_IDS, TASKS


def test_load_config_defaults_to_hardcoded_without_model_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_BASE_URL", raising=False)
    monkeypatch.delenv("INFERENCE_FLOW", raising=False)
    monkeypatch.delenv("FLOW_MODE", raising=False)

    config = load_config(Namespace(flow=None, task=None, debug=False, report=None))

    assert config.flow_mode == FlowMode.HARDCODED
    assert config.api_key is None
    assert config.api_base_url == DEFAULT_API_BASE_URL
    assert config.model_top_p == 1.0
    assert config.model_seed == 42
    assert config.model_max_tokens == 512


def test_load_config_defaults_to_model_when_token_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("INFERENCE_FLOW", raising=False)
    monkeypatch.delenv("FLOW_MODE", raising=False)

    config = load_config(Namespace(flow=None, task=None, debug=False, report=None))

    assert config.flow_mode == FlowMode.MODEL
    assert config.api_key == "hf_test_token"


def test_load_config_accepts_api_key_as_model_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("API_KEY", "api_test_token")
    monkeypatch.delenv("INFERENCE_FLOW", raising=False)
    monkeypatch.delenv("FLOW_MODE", raising=False)

    config = load_config(Namespace(flow=None, task=None, debug=False, report=None))

    assert config.flow_mode == FlowMode.MODEL
    assert config.api_key == "api_test_token"


def test_load_config_allows_explicit_hardcoded_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")

    config = load_config(Namespace(flow="hardcoded", task=None, debug=False, report=None))

    assert config.flow_mode == FlowMode.HARDCODED


def test_load_config_rejects_explicit_model_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    with pytest.raises(ValueError, match="HF_TOKEN or API_KEY"):
        load_config(Namespace(flow="model", task=None, debug=False, report=None))


def test_default_inference_tasks_cover_one_task_per_difficulty() -> None:
    assert choose_tasks(task_override=None, task_name=None) == list(DEFAULT_INFERENCE_TASK_IDS)
    assert {
        TASKS[task_id].difficulty for task_id in DEFAULT_INFERENCE_TASK_IDS
    } == {Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD}


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not available")
def test_inference_smoke_output(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    image_name = "incident-triage-env:test"
    report_path = tmp_path / "hardcoded-report.json"

    subprocess.run(
        ["docker", "build", "-t", image_name, "."],
        cwd=repo_root,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    env = os.environ.copy()
    env["LOCAL_IMAGE_NAME"] = image_name

    result = subprocess.run(
        [sys.executable, "inference.py", "--report", str(report_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    lines = [line for line in result.stdout.splitlines() if line.strip()]

    expected_episodes = len(DEFAULT_INFERENCE_TASK_IDS)
    assert sum(line.startswith("[START]") for line in lines) == expected_episodes
    assert sum(line.startswith("[END]") for line in lines) == expected_episodes
    assert any(line.startswith("[STEP]") for line in lines)
    assert all(
        line.startswith("[START]") or line.startswith("[STEP]") or line.startswith("[END]")
        for line in lines
    )
    end_lines = [line for line in lines if line.startswith("[END]")]
    assert all(re.search(r"score=\d+\.\d{2}\b", line) for line in end_lines)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert len(report["episodes"]) == expected_episodes
    assert [episode["task_id"] for episode in report["episodes"]] == list(DEFAULT_INFERENCE_TASK_IDS)
    assert all(0.75 <= episode["score"] < 0.99 for episode in report["episodes"])


def test_hardcoded_policy_scores_below_perfect_on_all_tasks() -> None:
    env = IncidentTriageEnvironment()
    policy = HardcodedPolicy()

    for task_id in TASK_IDS:
        observation = env.reset(task_id=task_id)
        while not observation.done and remaining_steps(observation) > 0:
            decision = policy.choose_action(observation)
            assert decision.action is not None
            observation = env.step(decision.action)

        assert 0.75 <= observation.final_score < 0.99
