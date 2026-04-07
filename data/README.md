# Dataset Guide

Each file under `data/tasks/` defines one self-contained task.

## Design Rules

- Keep one JSON file per task.
- The `assigned_ticket_id` must point to a ticket in the same file.
- `linked_email_thread_ids` on the assigned ticket should represent current incident context.
- Historical tickets should be reachable through `search_tickets(...)`.
- Historical email threads should be reachable through `search_email_threads(...)`.
- `required_evidence_ids` should refer to ticket ids or historical email-thread ids the grader expects.

## Minimal Workflow For Adding A Task

1. Copy an existing JSON file.
2. Update ticket and email records.
3. Set `expected_decision`, `canonical_ticket_id`, and `required_evidence_ids`.
4. Run:
   - `uv run pytest`
   - `uv run openenv validate`
   - `uv run python inference.py --flow hardcoded`
