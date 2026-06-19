"""Deterministic delivery policy for scheduled notifications."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


_BYPASS_PRIORITIES = frozenset({"error", "critical", "approval"})


@dataclass(frozen=True)
class NotificationDecision:
    deliver: bool
    reason: str


class NotificationPolicy:
    def __init__(self, quiet_start_hour: int = 23, quiet_end_hour: int = 8):
        self.quiet_start_hour = int(quiet_start_hour) % 24
        self.quiet_end_hour = int(quiet_end_hour) % 24

    def is_quiet(self, now: datetime) -> bool:
        start = self.quiet_start_hour
        end = self.quiet_end_hour
        if start == end:
            return False
        if start < end:
            return start <= now.hour < end
        return now.hour >= start or now.hour < end

    def decide(
        self,
        *,
        now: datetime,
        priority: str = "normal",
        user_initiated: bool = False,
    ) -> NotificationDecision:
        normalized_priority = str(priority or "normal").strip().lower()
        if user_initiated:
            return NotificationDecision(True, "user_initiated")
        if normalized_priority in _BYPASS_PRIORITIES:
            return NotificationDecision(True, f"priority:{normalized_priority}")
        if self.is_quiet(now):
            return NotificationDecision(False, "quiet_hours")
        return NotificationDecision(True, "normal_delivery")
