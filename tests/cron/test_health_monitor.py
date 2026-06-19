import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from cron.health_monitor import HealthMonitor


def test_health_monitor_runs_when_due_and_persists_report(tmp_path):
    monitor = HealthMonitor(tmp_path, interval_minutes=60, min_free_mb=1)
    now = datetime(2026, 6, 19, 10, 0, tzinfo=timezone.utc)

    report = monitor.run_if_due(now=now)

    assert report is not None
    assert report["status"] in {"ok", "warning", "critical"}
    assert monitor.report_path.exists()
    assert json.loads(monitor.report_path.read_text(encoding="utf-8"))["checked_at"]


def test_health_monitor_skips_until_interval_elapses(tmp_path):
    monitor = HealthMonitor(tmp_path, interval_minutes=60, min_free_mb=1)
    now = datetime(2026, 6, 19, 10, 0, tzinfo=timezone.utc)

    assert monitor.run_if_due(now=now) is not None
    assert monitor.run_if_due(now=now + timedelta(minutes=30)) is None
    assert monitor.run_if_due(now=now + timedelta(minutes=61)) is not None


def test_low_disk_space_is_critical(tmp_path):
    monitor = HealthMonitor(tmp_path, interval_minutes=60, min_free_mb=1024)
    disk = type("Disk", (), {"total": 2000, "used": 1900, "free": 100})()

    with patch("cron.health_monitor.shutil.disk_usage", return_value=disk):
        report = monitor.run(now=datetime.now(timezone.utc))

    assert report["status"] == "critical"
    assert any(issue["check"] == "disk_free" for issue in report["issues"])


def test_report_does_not_include_config_secret_values(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("api_key: super-secret-value\n", encoding="utf-8")
    monitor = HealthMonitor(tmp_path, config_path=config_path, min_free_mb=1)

    monitor.run(now=datetime.now(timezone.utc))

    assert "super-secret-value" not in monitor.report_path.read_text(encoding="utf-8")
