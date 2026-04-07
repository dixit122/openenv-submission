"""Episode runner and policy orchestration for inference.py."""

from __future__ import annotations

import asyncio
from typing import Protocol

from action_rendering import render_action
from client import IncidentTriageEnv
from grading import MIN_NORMALIZED_SCORE, clamp_normalized_score
from task_bank import DEFAULT_INFERENCE_TASK_IDS, TASK_IDS
from .config import FlowMode, InferenceConfig
from .hardcoded_policy import HardcodedPolicy
from .model_policy import ModelPolicy
from .observation import remaining_steps
from .telemetry import (
    DebugLogger,
    EpisodeTrace,
    PolicyDecision,
    RunReporter,
    StepTrace,
    log_end,
    log_start,
    log_step,
)


class Policy(Protocol):
    """Protocol implemented by supported policy flows."""

    label: str

    def choose_action(self, observation) -> PolicyDecision:
        ...

    def close(self) -> None:
        ...


def choose_tasks(task_override: str | None, task_name: str | None) -> list[str]:
    """Resolve the set of tasks to run."""

    selected_task = task_override or task_name
    if selected_task is None:
        return list(DEFAULT_INFERENCE_TASK_IDS)

    if selected_task not in TASK_IDS:
        raise ValueError(f"Unknown task_id '{selected_task}'. Known tasks: {list(TASK_IDS)}")
    return [selected_task]


def build_policy(config: InferenceConfig, debug_logger: DebugLogger) -> Policy:
    """Construct the configured policy implementation."""

    if config.flow_mode == FlowMode.HARDCODED:
        return HardcodedPolicy()

    return ModelPolicy.from_config(config, debug_logger.log)


async def run_episode(
    env: IncidentTriageEnv,
    policy: Policy,
    task_id: str,
    config: InferenceConfig,
    debug_logger: DebugLogger,
) -> EpisodeTrace:
    """Run a single task episode and return a structured trace."""

    rewards: list[float] = []
    step_traces: list[StepTrace] = []
    steps_taken = 0
    score = MIN_NORMALIZED_SCORE
    success = False
    observation = None
    termination_reason: str | None = None

    log_start(task=task_id, env=config.benchmark, model=policy.label)
    try:
        result = await env.reset(task_id=task_id)
        observation = result.observation

        while not result.done and remaining_steps(observation) > 0:
            decision = policy.choose_action(observation)
            if decision.action is None:
                termination_reason = decision.error or "Policy did not return an action."
                debug_logger.log(termination_reason)
                break

            result = await env.step(decision.action)
            observation = result.observation
            reward = float(result.reward or 0.0)
            action_text = render_action(decision.action)

            rewards.append(reward)
            steps_taken += 1
            step_trace = StepTrace(
                step=steps_taken,
                action=action_text,
                reward=reward,
                done=result.done,
                error=observation.last_action_error,
                model_response=decision.model_response,
                prompt_mode=decision.prompt_mode,
            )
            step_traces.append(step_trace)
            log_step(
                step=steps_taken,
                action=action_text,
                reward=reward,
                done=result.done,
                error=observation.last_action_error,
            )

        if observation is not None:
            score = clamp_normalized_score(float(observation.final_score or MIN_NORMALIZED_SCORE))
            success = score >= config.success_score_threshold
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    last_error = termination_reason
    grading_feedback = None
    if observation is not None:
        last_error = observation.last_action_error or termination_reason
        grading_feedback = observation.last_resolution_feedback

    final_action = step_traces[-1].action if step_traces else None
    final_model_response = step_traces[-1].model_response if step_traces else None
    return EpisodeTrace(
        task_id=task_id,
        flow_mode=config.flow_mode.value,
        model_label=policy.label,
        success=success,
        steps=steps_taken,
        score=score,
        rewards=rewards,
        cumulative_reward=round(sum(rewards), 3),
        last_error=last_error,
        final_action=final_action,
        grading_feedback=grading_feedback,
        final_model_response=final_model_response,
        termination_reason=termination_reason,
        step_traces=step_traces,
    )


async def run_inference(config: InferenceConfig, task_override: str | None = None) -> list[EpisodeTrace]:
    """Run the configured inference flow against one or more tasks."""

    debug_logger = DebugLogger(enabled=config.debug_enabled)
    debug_logger.log(
        "debug enabled; "
        f"flow={config.flow_mode.value} task_override={task_override or 'none'} "
        f"model={config.model_name} base_url={config.api_base_url}"
    )

    policy = build_policy(config, debug_logger)
    reporter = RunReporter(config.report_path)
    env = await IncidentTriageEnv.from_docker_image(config.image_name)

    try:
        for task_id in choose_tasks(task_override, config.task_name):
            reporter.record(await run_episode(env, policy, task_id, config, debug_logger))
    finally:
        reporter.write()
        try:
            await env.close()
        except Exception as exc:
            debug_logger.log(f"environment close failed: {exc}")
        try:
            policy.close()
        except Exception as exc:
            debug_logger.log(f"policy close failed: {exc}")

    return reporter.episodes


def run_sync(config: InferenceConfig, task_override: str | None = None) -> list[EpisodeTrace]:
    """Synchronous wrapper used by the root inference entrypoint."""

    return asyncio.run(run_inference(config, task_override=task_override))
