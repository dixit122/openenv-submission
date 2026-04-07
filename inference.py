"""Inference entrypoint for the incident triage environment.

Supported flows:
- `hardcoded`: deterministic reference policy that demonstrates environment interaction with a small amount of intentional grading headroom.
- `model`: fully model-driven policy where the model chooses every environment action.

If `--flow` is omitted, the script chooses `model` when `HF_TOKEN` or `API_KEY`
is set, otherwise it falls back to `hardcoded`.

The script emits only `[START]`, `[STEP]`, and `[END]` lines to stdout.
Debug output is sent to stderr when `DEBUG=1` or `--debug` is enabled.
"""

from __future__ import annotations

from inference_runtime import load_config, parse_args
from inference_runtime.runner import run_sync


def main() -> None:
    args = parse_args()
    config = load_config(args)
    run_sync(config, task_override=args.task)


if __name__ == "__main__":
    main()
