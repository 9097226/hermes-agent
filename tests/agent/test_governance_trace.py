import json
from concurrent.futures import ThreadPoolExecutor

from agent.governance_trace import GovernanceTraceStore


def test_turn_start_writes_trace_and_checkpoint(tmp_path):
    store = GovernanceTraceStore("session-1", root=tmp_path)

    event = store.start_turn("analyze project")

    assert event["stage"] == "INIT"
    assert store.trace_path.exists()
    checkpoint = json.loads(store.checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["event_count"] == 1
    assert checkpoint["last_stage"] == "INIT"


def test_tool_result_creates_hashed_evidence_without_raw_values(tmp_path):
    store = GovernanceTraceStore("session-2", root=tmp_path)
    store.start_turn("test")

    event = store.record_tool_result(
        tool_name="terminal",
        args={"command": "echo secret-value"},
        result='{"stdout":"secret-result","exit_code":0}',
        tool_call_id="call-1",
        failed=False,
        blocked=False,
        duration_seconds=0.2,
    )

    serialized = store.trace_path.read_text(encoding="utf-8")
    assert "secret-value" not in serialized
    assert "secret-result" not in serialized
    assert event["metadata"]["evidence_id"].startswith("EVD-")
    assert len(event["metadata"]["args_hash"]) == 64
    assert len(event["metadata"]["result_hash"]) == 64


def test_blocked_tool_is_traced_but_not_evidence(tmp_path):
    store = GovernanceTraceStore("session-3", root=tmp_path)

    event = store.record_tool_result(
        "send_message", {"text": "hello"}, '{"error":"approval required"}',
        "call-2", failed=True, blocked=True,
    )

    assert event["status"] == "FAIL"
    assert event["metadata"]["blocked"] is True
    assert "evidence_id" not in event["metadata"]


def test_qa0_passes_valid_trace_and_detects_corruption(tmp_path):
    store = GovernanceTraceStore("session-4", root=tmp_path)
    store.record_tool_result("read_file", {"path": "a"}, "ok", "call-3", failed=False)

    passed = store.run_qa0()
    assert passed["passed"] is True

    lines = store.trace_path.read_text(encoding="utf-8").splitlines()
    event = json.loads(lines[0])
    event["metadata"].pop("result_hash")
    lines[0] = json.dumps(event)
    store.trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    failed = store.run_qa0()
    assert failed["passed"] is False
    assert any("result_hash" in issue for issue in failed["issues"])


def test_concurrent_trace_writes_remain_valid_jsonl(tmp_path):
    store = GovernanceTraceStore("session-5", root=tmp_path)

    def write(index: int):
        store.record_tool_result(
            "read_file", {"path": str(index)}, f"result-{index}", f"call-{index}", failed=False
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(write, range(20)))

    events = [json.loads(line) for line in store.trace_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 20
    assert len({event["event_id"] for event in events}) == 20
    checkpoint = json.loads(store.checkpoint_path.read_text(encoding="utf-8"))
    assert checkpoint["event_count"] == 20


def test_route_decision_is_checkpointed_without_raw_user_message(tmp_path):
    store = GovernanceTraceStore("route", root=tmp_path)

    event = store.record_route(
        recommended_path="code_only",
        cognitive_type="mechanical",
        risk="low",
        reason="matched secret task text",
    )

    assert event["stage"] == "ROUTE"
    assert event["metadata"]["recommended_path"] == "code_only"
    assert "secret task text" not in store.trace_path.read_text(encoding="utf-8")
