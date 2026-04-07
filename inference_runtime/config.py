"""Configuration loading for inference runs."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

DEFAULT_API_BASE_URL = "https://router.huggingface.co/v1"
DEFAULT_IMAGE_NAME = "incident-triage-env:latest"
DEFAULT_MODEL_NAME = "openai/gpt-oss-120b"
DEFAULT_BENCHMARK = "incident_triage_env"
SUCCESS_SCORE_THRESHOLD = 0.75
TRUTHY_VALUES = {"1", "true", "yes", "on"}


class FlowMode(str, Enum):
    """Supported inference policy modes."""

    HARDCODED = "hardcoded"
    MODEL = "model"


@dataclass(frozen=True, slots=True)
class InferenceConfig:
    """Runtime configuration resolved from CLI arguments and environment variables."""

    benchmark: str
    image_name: str
    api_key: str | None
    api_base_url: str
    model_name: str
    model_temperature: float
    model_top_p: float
    model_seed: int
    model_max_tokens: int
    task_name: str | None
    flow_mode: FlowMode
    debug_enabled: bool
    success_score_threshold: float
    report_path: Path | None

    @property
    def model_label(self) -> str:
        return (
            "hardcoded-reference"
            if self.flow_mode == FlowMode.HARDCODED
            else self.model_name
        )


def get_api_key() -> str | None:
    """Return the supported model API token, if present."""

    return os.getenv("HF_TOKEN") or os.getenv("API_KEY")


def get_default_base_url() -> str:
    """Return the default Hugging Face router URL."""

    return DEFAULT_API_BASE_URL


def parse_args() -> argparse.Namespace:
    """Parse the CLI arguments accepted by the root inference script."""

    parser = argparse.ArgumentParser(description="Run incident triage inference flows.")
    parser.add_argument(
        "--flow",
        choices=[mode.value for mode in FlowMode],
        default=None,
        help=(
            "Optional flow override. Defaults to model when HF_TOKEN or API_KEY is set; "
            "otherwise defaults to hardcoded."
        ),
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional single task_id to run. Overrides TASK_NAME and INCIDENT_TRIAGE_TASK.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logs on stderr.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional report file path. Use .json for full traces or .csv for episode summaries.",
    )
    return parser.parse_args()


def parse_flow_mode(value: str | None) -> FlowMode:
    """Parse a flow mode from CLI or environment values."""

    resolved = (value or FlowMode.HARDCODED.value).strip().lower()
    try:
        return FlowMode(resolved)
    except ValueError as exc:
        supported = ", ".join(mode.value for mode in FlowMode)
        raise ValueError(
            f"Unsupported flow mode '{resolved}'. Expected one of: {supported}"
        ) from exc


def resolve_flow_mode(value: str | None, *, has_api_key: bool) -> FlowMode:
    """Resolve the active flow mode, defaulting based on model credential presence."""

    if value is None:
        return FlowMode.MODEL if has_api_key else FlowMode.HARDCODED
    return parse_flow_mode(value)


def load_config(args: argparse.Namespace) -> InferenceConfig:
    """Load the inference configuration from CLI arguments and environment variables."""

    env_flow = os.getenv("INFERENCE_FLOW") or os.getenv("FLOW_MODE")
    env_debug = os.getenv("DEBUG", "").strip().lower() in TRUTHY_VALUES
    report_path = Path(args.report).expanduser() if args.report else None
    api_key = get_api_key()
    flow_mode = resolve_flow_mode(
        args.flow or env_flow, has_api_key=api_key is not None
    )

    if flow_mode == FlowMode.MODEL and api_key is None:
        raise ValueError("Model flow requires HF_TOKEN or API_KEY.")

    return InferenceConfig(
        benchmark=os.getenv("BENCHMARK")
        or os.getenv("INCIDENT_TRIAGE_BENCHMARK")
        or DEFAULT_BENCHMARK,
        image_name=os.getenv("LOCAL_IMAGE_NAME")
        or os.getenv("IMAGE_NAME")
        or DEFAULT_IMAGE_NAME,
        api_key=api_key,
        api_base_url=(os.getenv("API_BASE_URL") or get_default_base_url()).rstrip("/"),
        model_name=os.getenv("MODEL_NAME") or DEFAULT_MODEL_NAME,
        model_temperature=float(os.getenv("MODEL_TEMPERATURE", "0.0")),
        model_top_p=float(os.getenv("MODEL_TOP_P", "1.0")),
        model_seed=int(os.getenv("MODEL_SEED", "42")),
        model_max_tokens=int(os.getenv("MODEL_MAX_TOKENS", "512")),
        task_name=os.getenv("TASK_NAME") or os.getenv("INCIDENT_TRIAGE_TASK"),
        flow_mode=flow_mode,
        debug_enabled=env_debug or args.debug,
        success_score_threshold=SUCCESS_SCORE_THRESHOLD,
        report_path=report_path,
    )
