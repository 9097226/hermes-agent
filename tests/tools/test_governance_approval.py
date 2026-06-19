from unittest.mock import patch

import tools.approval as approval


def _clear(key: str) -> None:
    approval.clear_session(key)


def test_p5_is_fail_closed_without_interactive_approval(monkeypatch):
    key = "p5-noninteractive"
    _clear(key)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)

    token = approval.set_current_session_key(key)
    try:
        with patch("tools.approval._is_gateway_approval_context", return_value=False):
            result = approval.check_governance_approval(
                "p5.external_communication", "send_message", "External communication"
            )
    finally:
        approval.reset_current_session_key(token)

    assert result["approved"] is False
    assert result["status"] == "blocked"


def test_p5_cli_approval_can_be_granted_for_session(monkeypatch):
    key = "p5-cli"
    _clear(key)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    token = approval.set_current_session_key(key)
    try:
        with patch("tools.approval._is_gateway_approval_context", return_value=False):
            result = approval.check_governance_approval(
                "p5.external_communication",
                "send_message",
                "External communication",
                approval_callback=lambda *_args, **_kwargs: "session",
            )
            second = approval.check_governance_approval(
                "p5.external_communication", "send_message", "External communication"
            )
    finally:
        approval.reset_current_session_key(token)
        _clear(key)

    assert result["approved"] is True
    assert second["approved"] is True


def test_p5_gateway_requires_explicit_approval(monkeypatch):
    key = "p5-gateway"
    _clear(key)
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)

    token = approval.set_current_session_key(key)
    try:
        with patch("tools.approval._is_gateway_approval_context", return_value=True):
            result = approval.check_governance_approval(
                "p5.financial_action", "payment_transfer", "Financial operation"
            )
    finally:
        approval.reset_current_session_key(token)
        _clear(key)

    assert result["approved"] is False
    assert result["status"] == "approval_required"
    assert result["rule_id"] == "p5.financial_action"


def test_p5_cron_is_always_denied(monkeypatch):
    key = "p5-cron"
    _clear(key)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    token = approval.set_current_session_key(key)
    try:
        with patch("tools.approval._is_gateway_approval_context", return_value=False):
            result = approval.check_governance_approval(
                "p5.deployment_action", "deploy_service", "Production deployment"
            )
    finally:
        approval.reset_current_session_key(token)

    assert result["approved"] is False
    assert result["status"] == "blocked"
    assert "cron" in result["message"].lower()
