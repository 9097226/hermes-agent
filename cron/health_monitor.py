"""Scheduled deterministic Hermes health checks with durable reports."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from hermes_constants import get_config_path


class HealthMonitor:
    def __init__(
        self,
        hermes_home: Path,
        *,
        interval_minutes: int = 60,
        min_free_mb: int = 512,
        config_path: Optional[Path] = None,
    ):
        self.hermes_home = Path(hermes_home)
        self.interval_minutes = max(1, int(interval_minutes))
        self.min_free_mb = max(1, int(min_free_mb))
        self.config_path = Path(config_path) if config_path is not None else get_config_path()
        self.health_dir = self.hermes_home / "governance" / "health"
        self.report_path = self.health_dir / "latest.json"
        self.state_path = self.health_dir / "state.json"

    @staticmethod
    def _atomic_write(path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".tmp-{uuid.uuid4().hex}")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp, path)

    def _last_checked_at(self) -> Optional[datetime]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            value = datetime.fromisoformat(str(data["last_checked_at"]))
            return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def is_due(self, now: datetime) -> bool:
        last = self._last_checked_at()
        if last is None:
            return True
        return (now - last).total_seconds() >= self.interval_minutes * 60

    def run_if_due(self, *, now: Optional[datetime] = None) -> Optional[dict]:
        current = now or datetime.now(timezone.utc)
        if not self.is_due(current):
            return None
        return self.run(now=current)

    def run(self, *, now: Optional[datetime] = None) -> dict:
        current = now or datetime.now(timezone.utc)
        issues: list[dict] = []
        checks: dict[str, dict] = {}

        self.health_dir.mkdir(parents=True, exist_ok=True)
        writable = os.access(self.health_dir, os.W_OK)
        checks["governance_dir"] = {"ok": writable, "path_exists": self.health_dir.exists()}
        if not writable:
            issues.append({"check": "governance_dir", "severity": "critical", "message": "Governance directory is not writable"})

        disk = shutil.disk_usage(self.hermes_home)
        free_mb = int(disk.free / (1024 * 1024))
        disk_ok = free_mb >= self.min_free_mb
        checks["disk_free"] = {"ok": disk_ok, "free_mb": free_mb, "minimum_mb": self.min_free_mb}
        if not disk_ok:
            issues.append({"check": "disk_free", "severity": "critical", "message": "Free disk space is below the configured floor"})

        config_keys: list[str] = []
        config_ok = False
        config_error: Optional[str] = None
        try:
            import yaml

            loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise ValueError("config root is not a mapping")
            config_keys = sorted(str(key) for key in loaded.keys())
            config_ok = True
        except Exception as exc:
            config_error = type(exc).__name__
            issues.append({"check": "config", "severity": "warning", "message": f"Config could not be parsed: {config_error}"})
        checks["config"] = {"ok": config_ok, "top_level_keys": config_keys, "error_type": config_error}

        status = "ok"
        if any(issue["severity"] == "critical" for issue in issues):
            status = "critical"
        elif issues:
            status = "warning"

        report = {
            "schema_version": "1.0",
            "checked_at": current.isoformat(),
            "status": status,
            "checks": checks,
            "issues": issues,
        }
        self._atomic_write(self.report_path, report)
        self._atomic_write(self.state_path, {"last_checked_at": current.isoformat(), "last_status": status})
        return report
