from pathlib import Path

import yaml

from task_bank import TASKS, TASK_IDS


def test_openenv_manifest_declares_all_tasks_with_graders() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "openenv.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))

    task_entries = manifest.get("tasks")
    assert isinstance(task_entries, list)

    manifest_ids = {entry["id"] for entry in task_entries}
    assert manifest_ids == set(TASK_IDS)

    for entry in task_entries:
        task = TASKS[entry["id"]]
        assert entry["difficulty"] == task.difficulty.value
        assert entry["objective"] == task.objective

        grader = entry.get("grader")
        assert isinstance(grader, dict)
        assert grader["type"] == "deterministic_server_side"
        assert grader["implementation"] == "grading.resolution:grade_resolution"
        assert grader["success_threshold"] == 0.75
        assert grader["score_range"] == {"min": 0.01, "max": 0.99}
        assert grader["reward_range"] == {"min": 0.0, "max": 1.0}
        assert grader["criteria"] == [
            "decision correctness",
            "canonical ticket correctness when applicable",
            "evidence coverage",
            "confidence calibration",
        ]
