from datetime import datetime, timezone

from cron.notification_policy import NotificationPolicy


def _at(hour: int):
    return datetime(2026, 6, 19, hour, 0, tzinfo=timezone.utc)


def test_normal_notification_is_suppressed_during_quiet_hours():
    policy = NotificationPolicy(quiet_start_hour=23, quiet_end_hour=8)

    decision = policy.decide(now=_at(23), priority="normal", user_initiated=False)

    assert decision.deliver is False
    assert decision.reason == "quiet_hours"


def test_daytime_notification_is_delivered():
    policy = NotificationPolicy(quiet_start_hour=23, quiet_end_hour=8)
    assert policy.decide(now=_at(12), priority="normal", user_initiated=False).deliver is True


def test_error_critical_and_approval_bypass_quiet_hours():
    policy = NotificationPolicy(quiet_start_hour=23, quiet_end_hour=8)

    for priority in ("error", "critical", "approval"):
        assert policy.decide(now=_at(2), priority=priority, user_initiated=False).deliver is True


def test_user_initiated_trigger_bypasses_quiet_hours():
    policy = NotificationPolicy(quiet_start_hour=23, quiet_end_hour=8)
    assert policy.decide(now=_at(1), priority="normal", user_initiated=True).deliver is True


def test_equal_start_and_end_disables_quiet_hours():
    policy = NotificationPolicy(quiet_start_hour=8, quiet_end_hour=8)
    assert policy.decide(now=_at(8), priority="normal", user_initiated=False).deliver is True
