---
title: Incident Triage OpenEnv
emoji: 🧭
colorFrom: yellow
colorTo: indigo
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - incident-triage
---

# Incident Triage OpenEnv

`incident_triage_env` is a dataset-backed OpenEnv environment for enterprise incident triage.
An agent receives one Jira-style ticket, opens ticket sections incrementally, reads the current linked
incident email thread, searches historical tickets and historical email threads, and submits one of four
deterministic decisions:

- `duplicate`
- `new_issue`
- `misrouted`
- `needs_more_info`

## Architecture

### Environment-Owned Logic

The following logic is backed into the environment server and therefore applies equally to your baseline,
our local heuristic runner, or any external evaluator agent used in the hackathon:

- task loading from dataset JSON files
- assignment of the active task on `reset()`
- incremental section gating for tickets
- visibility of current linked emails versus historical searchable emails
- deterministic ticket search and email-thread search
- reward shaping for exploration, search quality, repeated actions, and final submission
- terminal grading and normalized `final_score` in `[0.01, 0.99]`

### Client-Owned Logic

The root `inference.py` is now a thin entrypoint. The actual runtime lives in modular policy and
support modules under `inference_runtime/`. It decides:

- which sections to open
- which queries to issue
- which historical evidence to inspect after search
- what final decision to submit

That baseline is replaceable. The environment behavior above does not depend on it.

## Codebase Structure

```text
.
├── Dockerfile
├── action_rendering.py
├── client.py
├── data/
│   ├── README.md
│   └── tasks/
│       ├── easy_email_verification.json
│       ├── easy_obvious_duplicate.json
│       ├── hard_regression_not_duplicate.json
│       ├── medium_missing_artifacts.json
│       └── medium_new_issue_looks_duplicate.json
├── grading/
│   ├── __init__.py
│   ├── resolution.py
│   └── search.py
├── inference.py
├── inference_runtime/
│   ├── __init__.py
│   ├── action_validation.py
│   ├── config.py
│   ├── hardcoded_policy.py
│   ├── model_policy.py
│   ├── observation.py
│   ├── runner.py
│   └── telemetry.py
├── models.py
├── openenv.yaml
├── pyproject.toml
├── README.md
├── server/
│   ├── __init__.py
│   ├── app.py
│   └── incident_triage_environment.py
├── task_bank.py
└── tests/
    ├── test_environment.py
    └── test_inference.py
```

## Client Tools And Interfaces

The agent interacts through a single typed action model, `IncidentTriageAction`.
The currently available tools are:

- `open_ticket(ticket_id, section)`
  Opens one ticket section at a time. Supported sections are:
  - `summary`
  - `metadata`
  - `error_message`
  - `error_signature`
  - `stack_trace`
  - `logs`
  - `linked_emails`

- `open_email_thread(thread_id)`
  Opens a specific email thread. The assigned ticket may expose current linked incident emails after the
  `linked_emails` section is opened. Historical email threads are not handed over directly; the agent must
  discover them via `search_email_threads(...)`.

- `search_tickets(query, top_k)`
  Searches historical tickets only. The assigned ticket is excluded from this index.

- `search_email_threads(query, top_k)`
  Searches historical email threads only. Current linked incident emails from the assigned ticket are excluded
  from this index, so the agent must search history the way a human triager would.

- `submit_resolution(decision, canonical_ticket_id, evidence_ids, confidence)`
  Ends the episode and triggers deterministic grading.

## Episode Flow

A normal episode is structured like this:

1. `reset(task_id=...)` returns the task summary and the assigned ticket header.
2. The agent opens ticket sections incrementally to gather signal.
3. The agent opens the `linked_emails` section, then reads the current incident email thread.
4. Using error text, signatures, and email language, the agent searches historical tickets and historical email threads.
5. The agent optionally opens search hits for deeper inspection.
6. The agent submits one resolution plus evidence ids.
7. The environment returns a terminal reward and `final_score`.

## Adding New Data

New tasks are intentionally data-first.

1. Copy one of the files under `data/tasks/`.
2. Give it a new `task_id` and update the ticket/email corpus.
3. Ensure `assigned_ticket_id`, `canonical_ticket_id`, and `required_evidence_ids` reference valid ids.
4. Restart the server or rerun the process.

No environment code changes are required for standard task additions.

## Local Development

Install dependencies with `uv`:

```bash
uv sync --extra dev
```

Run tests:

```bash
uv run pytest
```

Validate the OpenEnv structure:

```bash
uv run openenv validate
```

Run the default baseline with no model token:

```bash
uv run python inference.py
```

By default this runs a representative 3-task subset:

- `easy_obvious_duplicate`
- `medium_missing_artifacts`
- `hard_regression_not_duplicate`

By default, `inference.py` runs against a Docker containerized environment,
similar to the hackathon evaluator flow.

Run the model-driven flow by providing `HF_TOKEN` or `API_KEY`:

```bash
HF_TOKEN=your_token MODEL_NAME=your_model uv run python inference.py
```

For debugging and offline analysis:

```bash
DEBUG=1 HF_TOKEN=your_token MODEL_NAME=your_model uv run python inference.py --report outputs/model-report.json
uv run python inference.py --flow hardcoded --report outputs/hardcoded-report.csv
```

Runtime configuration is controlled by environment variables:

- `LOCAL_IMAGE_NAME` or `IMAGE_NAME`: Docker image tag (default: `incident-triage-env:latest`)
- `HF_TOKEN` or `API_KEY`: model API key
- `API_BASE_URL`: model endpoint override. Defaults to `https://router.huggingface.co/v1`
- `MODEL_NAME`: model identifier
- `MODEL_TOP_P`: optional nucleus sampling override. Defaults to `1.0`
- `MODEL_SEED`: optional model seed override. Defaults to `42`
- `MODEL_MAX_TOKENS`: optional output token budget override. Defaults to `512`
- `MODEL_TEMPERATURE`: optional sampling temperature override. Defaults to `0.0`
- `TASK_NAME` or `INCIDENT_TRIAGE_TASK`: optional default single task
- `INFERENCE_FLOW` or `FLOW_MODE`: optional flow override
- `DEBUG`: enable stderr debug logs

Default flow selection:

- No `HF_TOKEN` or `API_KEY`: runs the hardcoded reference policy.
- `HF_TOKEN` or `API_KEY` present: runs the model-driven policy.
- `--flow` can still be used to force `hardcoded` or `model`.

Run the server locally:

```bash
uv run uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

## Docker

Build the root Docker image:

```bash
docker build -t incident-triage-env:latest .
```
