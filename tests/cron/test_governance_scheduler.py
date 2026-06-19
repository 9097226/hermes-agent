import ast
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cron import scheduler


def _quiet_config():
    return {
        "governance": {
            "quiet_hours": {"enabled": True, "start_hour": 23, "end_hour": 8}
        }
    }


def test_normal_cron_delivery_is_suppressed_but_not_failed_in_quiet_hours():
    job = {"id": "job-1", "name": "normal", "deliver": "telegram", "priority": "normal"}

    with (
        patch("cron.scheduler.load_config", return_value=_quiet_config()),
        patch("cron.scheduler._hermes_now", return_value=datetime(2026, 6, 19, 23, 30, tzinfo=timezone.utc)),
        patch("cron.scheduler._resolve_delivery_targets") as resolve_targets,
    ):
        result = scheduler._deliver_result(job, "normal output")

    assert result is None
    resolve_targets.assert_not_called()


def test_error_delivery_bypasses_quiet_hours():
    job = {"id": "job-2", "deliver": "local", "priority": "error"}

    with (
        patch("cron.scheduler.load_config", return_value=_quiet_config()),
        patch("cron.scheduler._hermes_now", return_value=datetime(2026, 6, 19, 2, 0, tzinfo=timezone.utc)),
    ):
        decision = scheduler._notification_decision(job)

    assert decision.deliver is True


def test_manual_trigger_bypasses_quiet_hours():
    job = {"id": "job-3", "priority": "normal", "manual_triggered_at": "2026-06-19T01:00:00+00:00"}

    with (
        patch("cron.scheduler.load_config", return_value=_quiet_config()),
        patch("cron.scheduler._hermes_now", return_value=datetime(2026, 6, 19, 1, 0, tzinfo=timezone.utc)),
    ):
        decision = scheduler._notification_decision(job)

    assert decision.deliver is True
    assert decision.reason == "user_initiated"


def test_tick_invokes_health_check_before_no_jobs_return():
    scheduler_path = Path(scheduler.__file__)
    module = ast.parse(scheduler_path.read_text(encoding="utf-8"))
    tick = next(node for node in ast.walk(module) if isinstance(node, ast.FunctionDef) and node.name == "tick")
    health_calls = [
        node for node in ast.walk(tick)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "_run_health_check_if_due"
    ]
    due_job_assignments = [
        node for node in ast.walk(tick)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "due_jobs" for target in node.targets)
    ]

    assert health_calls
    assert due_job_assignments
    assert min(node.lineno for node in health_calls) > min(node.lineno for node in due_job_assignments)
