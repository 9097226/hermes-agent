from agent.governance_policy import (
    GovernanceAction,
    GovernanceController,
    RiskLevel,
    classify_tool_call,
)


def test_read_only_tool_is_allowed():
    decision = classify_tool_call("read_file", {"path": "README.md"})

    assert decision.action is GovernanceAction.ALLOW
    assert decision.risk is RiskLevel.P1


def test_external_message_requires_p5_approval():
    decision = classify_tool_call(
        "send_message",
        {"platform": "email", "recipient": "user@example.com", "text": "hello"},
    )

    assert decision.action is GovernanceAction.REQUIRE_APPROVAL
    assert decision.risk is RiskLevel.P5
    assert decision.rule_id == "p5.external_communication"


def test_non_terminal_delete_requires_p5_approval():
    decision = classify_tool_call("cloud_storage", {"action": "delete", "object_id": "abc"})

    assert decision.action is GovernanceAction.REQUIRE_APPROVAL
    assert decision.risk is RiskLevel.P5
    assert decision.rule_id == "p5.destructive_action"


def test_payment_requires_p5_approval_without_leaking_values():
    decision = classify_tool_call(
        "payment_transfer",
        {"amount": 500, "account": "secret-account-number"},
    )

    assert decision.action is GovernanceAction.REQUIRE_APPROVAL
    assert decision.risk is RiskLevel.P5
    assert "secret-account-number" not in decision.reason


def test_deploy_and_publish_require_p5_approval():
    for tool_name, args in (
        ("deploy_service", {"environment": "production"}),
        ("package_manager", {"action": "publish", "name": "demo"}),
    ):
        decision = classify_tool_call(tool_name, args)
        assert decision.action is GovernanceAction.REQUIRE_APPROVAL
        assert decision.risk is RiskLevel.P5


def test_terminal_is_left_to_existing_terminal_approval_layer():
    decision = classify_tool_call("terminal", {"command": "rm -rf ./build"})

    assert decision.action is GovernanceAction.ALLOW
    assert decision.rule_id == "delegated.terminal_approval"


def test_browser_requires_tier0_attempt_first():
    controller = GovernanceController()

    blocked = controller.before_call("browser_navigate", {"url": "https://example.com"})
    controller.before_call("web_search", {"query": "example"})
    allowed = controller.before_call("browser_navigate", {"url": "https://example.com"})

    assert blocked.action is GovernanceAction.BLOCK
    assert blocked.rule_id == "router.tier0_required"
    assert allowed.action is GovernanceAction.ALLOW


def test_delegate_children_are_limited_per_turn():
    controller = GovernanceController(max_delegated_children=3)

    first = controller.before_call("delegate_task", {"tasks": [{}, {}]})
    second = controller.before_call("delegate_task", {"goal": "third child"})
    blocked = controller.before_call("delegate_task", {"goal": "fourth child"})

    assert first.action is GovernanceAction.ALLOW
    assert second.action is GovernanceAction.ALLOW
    assert blocked.action is GovernanceAction.BLOCK
    assert blocked.rule_id == "delegation.turn_limit"


def test_governance_controller_reset_starts_new_turn():
    controller = GovernanceController(max_delegated_children=1)
    assert controller.before_call("delegate_task", {"goal": "one"}).action is GovernanceAction.ALLOW
    assert controller.before_call("delegate_task", {"goal": "two"}).action is GovernanceAction.BLOCK

    controller.reset_for_turn()

    assert controller.before_call("delegate_task", {"goal": "new turn"}).action is GovernanceAction.ALLOW


def test_code_route_requires_deterministic_execution_before_browser_or_delegate():
    controller = GovernanceController()
    controller.configure_route("code_only")

    browser = controller.before_call("browser_navigate", {"url": "https://example.com"})
    delegate = controller.before_call("delegate_task", {"goal": "do it"})

    assert browser.action is GovernanceAction.BLOCK
    assert browser.rule_id == "router.code_first_required"
    assert delegate.action is GovernanceAction.BLOCK
    assert controller.route_satisfied is False

    assert controller.before_call("execute_code", {"code": "print(1)"}).action is GovernanceAction.ALLOW
    assert controller.route_satisfied is True
