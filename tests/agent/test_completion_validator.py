from agent.completion_validator import CompletionValidator
from agent.governance_trace import GovernanceTraceStore


def test_response_without_completion_claim_needs_no_evidence(tmp_path):
    store = GovernanceTraceStore("no-claim", root=tmp_path)
    validator = CompletionValidator(store)

    result = validator.validate("The project contains three Python modules.", qa0_passed=True)

    assert result.passed is True
    assert result.claims == []


def test_unverified_completion_claim_is_blocked(tmp_path):
    store = GovernanceTraceStore("no-evidence", root=tmp_path)
    validator = CompletionValidator(store)

    result = validator.validate("Done. I completed the requested changes.", qa0_passed=True)

    assert result.passed is False
    assert result.response.startswith("[系统强制]")
    assert "I completed the requested changes" not in result.response


def test_mutation_claim_does_not_bind_to_read_only_evidence(tmp_path):
    store = GovernanceTraceStore("read-only", root=tmp_path)
    store.record_tool_result("read_file", {"path": "a.py"}, "content", "call-1", failed=False)
    validator = CompletionValidator(store)

    result = validator.validate("I updated the file successfully.", qa0_passed=True)

    assert result.passed is False
    assert any(issue["required_kind"] == "mutation" for issue in result.issues)


def test_mutation_claim_binds_to_write_evidence(tmp_path):
    store = GovernanceTraceStore("write", root=tmp_path)
    event = store.record_tool_result("write_file", {"path": "a.py"}, "ok", "call-2", failed=False)
    validator = CompletionValidator(store)

    result = validator.validate("I updated the file successfully.", qa0_passed=True)

    assert result.passed is True
    assert result.bindings
    assert event["metadata"]["evidence_id"] in next(iter(result.bindings.values()))
    assert result.response.startswith("[系统强制]")


def test_test_pass_claim_requires_test_execution_evidence(tmp_path):
    store = GovernanceTraceStore("tests", root=tmp_path)
    store.record_tool_result("write_file", {"path": "a.py"}, "ok", "call-3", failed=False)
    validator = CompletionValidator(store)

    failed = validator.validate("All tests passed.", qa0_passed=True)
    store.record_tool_result(
        "terminal", {"command": "pytest -q"}, '{"exit_code":0}', "call-4", failed=False
    )
    passed = validator.validate("All tests passed.", qa0_passed=True)

    assert failed.passed is False
    assert passed.passed is True


def test_future_action_is_labeled_as_behavior_commitment(tmp_path):
    store = GovernanceTraceStore("commitment", root=tmp_path)
    validator = CompletionValidator(store)

    result = validator.validate("I will run the migration tomorrow.", qa0_passed=True)

    assert result.passed is True
    assert result.response.startswith("[行为承诺]")


def test_unsatisfied_code_route_blocks_llm_only_answer(tmp_path):
    store = GovernanceTraceStore("route-block", root=tmp_path)
    validator = CompletionValidator(store)

    result = validator.validate(
        "There are three files.",
        qa0_passed=True,
        route_satisfied=False,
    )

    assert result.passed is False
    assert result.response.startswith("[系统强制]")
    assert any(issue["required_kind"] == "code_route" for issue in result.issues)
