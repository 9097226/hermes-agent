import ast
import json
from pathlib import Path
from unittest.mock import patch

from run_agent import _governance_preflight_result


def test_governance_preflight_allows_read_only_tool():
    assert _governance_preflight_result("read_file", {"path": "README.md"}) is None


def test_governance_preflight_returns_structured_p5_block():
    with patch(
        "tools.approval.check_governance_approval",
        return_value={
            "approved": False,
            "status": "approval_required",
            "rule_id": "p5.external_communication",
            "message": "approval required",
        },
    ):
        raw = _governance_preflight_result("send_message", {"text": "hello"})

    result = json.loads(raw)
    assert result["error"] == "approval required"
    assert result["status"] == "approval_required"
    assert result["governance"]["risk"] == "P5"
    assert result["governance"]["rule_id"] == "p5.external_communication"


def test_both_tool_execution_paths_call_governance_preflight():
    run_agent_path = Path(__file__).resolve().parents[2] / "run_agent.py"
    module = ast.parse(run_agent_path.read_text(encoding="utf-8"))
    methods = {
        node.name: node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    for method_name in ("_execute_tool_calls_concurrent", "_execute_tool_calls_sequential"):
        calls = {
            node.func.id
            for node in ast.walk(methods[method_name])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "_governance_preflight_result" in calls


def test_both_tool_execution_paths_record_governance_events():
    run_agent_path = Path(__file__).resolve().parents[2] / "run_agent.py"
    module = ast.parse(run_agent_path.read_text(encoding="utf-8"))
    methods = {
        node.name: node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    for method_name in ("_execute_tool_calls_concurrent", "_execute_tool_calls_sequential"):
        attributes = {
            node.func.attr
            for node in ast.walk(methods[method_name])
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        assert "_record_governance_tool_event" in attributes


def test_run_conversation_starts_governance_turn():
    run_agent_path = Path(__file__).resolve().parents[2] / "run_agent.py"
    module = ast.parse(run_agent_path.read_text(encoding="utf-8"))
    run_conversation = next(
        node for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run_conversation"
    )
    attributes = {
        node.func.attr
        for node in ast.walk(run_conversation)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert "start_turn" in attributes
    assert "run_qa0" in attributes
    assert "record_route" in attributes
    called_names = {
        node.func.id
        for node in ast.walk(run_conversation)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "analyze_request" in called_names


def test_completion_validation_runs_before_session_persistence():
    run_agent_path = Path(__file__).resolve().parents[2] / "run_agent.py"
    module = ast.parse(run_agent_path.read_text(encoding="utf-8"))
    run_conversation = next(
        node for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run_conversation"
    )
    validator_calls = [
        node for node in ast.walk(run_conversation)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "CompletionValidator"
    ]
    persist_calls = [
        node for node in ast.walk(run_conversation)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_persist_session"
    ]

    assert validator_calls
    assert persist_calls
    # Error/interrupt branches may persist partial state earlier. The normal
    # final persistence call must occur after completion validation.
    assert min(node.lineno for node in validator_calls) < max(node.lineno for node in persist_calls)
