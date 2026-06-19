"""Persistent governance trace, checkpoints, and deterministic evidence IDs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from hermes_constants import get_hermes_home


_REQUIRED_EVENT_FIELDS = {"event_id", "timestamp", "ticket_id", "stage", "action", "status", "metadata"}
_TEST_COMMAND_RE = re.compile(
    r"(?:^|\s)(?:pytest|python\s+-m\s+pytest|unittest|npm\s+(?:run\s+)?test|pnpm\s+test|yarn\s+test|cargo\s+test|go\s+test)(?:\s|$)",
    re.IGNORECASE,
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _safe_session_name(session_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", session_id).strip("._") or "session"
    return f"{cleaned[:80]}-{_sha256(session_id)[:10]}"


def _evidence_kind(tool_name: str, args: Mapping[str, Any]) -> str:
    normalized = str(tool_name or "").lower()
    if normalized == "terminal":
        command = args.get("command")
        if isinstance(command, str) and _TEST_COMMAND_RE.search(command):
            return "test"
        return "execution"
    if normalized in {"write_file", "file_write", "create_file", "patch", "apply_patch", "edit_file", "file_edit"}:
        return "mutation"
    if normalized in {"send_message", "send_email", "email_send", "sms_send", "deploy_service", "payment_transfer"}:
        return "external"
    if normalized.startswith(("read_", "list_", "get_", "search_")) or normalized in {"web_search", "web_extract"}:
        return "read"
    if normalized in {"execute_code", "code_execution"}:
        return "execution"
    return "other"


class GovernanceTraceStore:
    """Append-only trace with an atomically replaced latest checkpoint."""

    def __init__(self, session_id: str, root: Optional[Path] = None):
        self.session_id = str(session_id or "unknown-session")
        self.root = Path(root) if root is not None else get_hermes_home() / "governance"
        self.session_dir = self.root / "sessions" / _safe_session_name(self.session_id)
        self.trace_path = self.session_dir / "trace.jsonl"
        self.checkpoint_path = self.session_dir / "checkpoint.json"
        self._lock = threading.RLock()
        self._event_count = 0
        self._evidence_ids: set[str] = set()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._load_existing_state()

    def _load_existing_state(self) -> None:
        if not self.trace_path.exists():
            return
        try:
            for line in self.trace_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                self._event_count += 1
                evidence_id = event.get("metadata", {}).get("evidence_id")
                if evidence_id:
                    self._evidence_ids.add(str(evidence_id))
        except (OSError, json.JSONDecodeError):
            # QA-0 will report malformed historical content. New writes remain
            # append-only so evidence is not silently discarded.
            self._event_count = 0
            self._evidence_ids.clear()

    def _make_event(
        self,
        *,
        stage: str,
        action: str,
        status: str,
        metadata: Optional[dict[str, Any]] = None,
        input_summary: str = "",
        output_summary: str = "",
        error: Optional[str] = None,
        duration_seconds: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "event_id": f"EVT-{uuid.uuid4().hex}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticket_id": self.session_id,
            "stage": stage,
            "actor": "hermes-engine",
            "action": action,
            "input_summary": input_summary,
            "output_summary": output_summary,
            "status": status,
            "error": error,
            "duration_seconds": max(0.0, float(duration_seconds or 0.0)),
            "metadata": metadata or {},
        }

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._event_count += 1
            evidence_id = event.get("metadata", {}).get("evidence_id")
            if evidence_id:
                self._evidence_ids.add(str(evidence_id))
            self._write_checkpoint(event)
            return event

    def _write_checkpoint(self, event: Mapping[str, Any]) -> None:
        checkpoint = {
            "schema_version": "1.0",
            "session_id": self.session_id,
            "event_count": self._event_count,
            "last_event_id": event.get("event_id"),
            "last_stage": event.get("stage"),
            "evidence_ids": sorted(self._evidence_ids),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        temp_path = self.checkpoint_path.with_suffix(f".tmp-{uuid.uuid4().hex}")
        temp_path.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, self.checkpoint_path)

    def start_turn(self, user_goal: str = "") -> dict[str, Any]:
        goal = str(user_goal or "")
        return self._append(
            self._make_event(
                stage="INIT",
                action="start_turn",
                status="PASS",
                input_summary=f"goal_chars={len(goal)};goal_hash={_sha256(goal)}",
            )
        )

    def record_route(
        self,
        *,
        recommended_path: str,
        cognitive_type: str,
        risk: str,
        reason: str,
    ) -> dict[str, Any]:
        return self._append(
            self._make_event(
                stage="ROUTE",
                action="classify_turn",
                status="PASS",
                input_summary=f"reason_hash={_sha256(str(reason or ''))}",
                output_summary=(
                    f"path={recommended_path};cognitive_type={cognitive_type};risk={risk}"
                ),
                metadata={
                    "recommended_path": str(recommended_path),
                    "cognitive_type": str(cognitive_type),
                    "risk": str(risk),
                    "reason_hash": _sha256(str(reason or "")),
                },
            )
        )

    def record_tool_result(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None,
        result: Any,
        tool_call_id: str,
        *,
        failed: bool,
        blocked: bool = False,
        duration_seconds: float = 0.0,
    ) -> dict[str, Any]:
        safe_args = args if isinstance(args, Mapping) else {}
        result_text = result if isinstance(result, str) else _canonical_json(result)
        args_hash = _sha256(_canonical_json(safe_args))
        result_hash = _sha256(result_text)
        metadata: dict[str, Any] = {
            "tool_name": str(tool_name),
            "tool_call_id": str(tool_call_id or ""),
            "arg_keys": sorted(str(key) for key in safe_args.keys()),
            "args_hash": args_hash,
            "result_hash": result_hash,
            "result_chars": len(result_text),
            "blocked": bool(blocked),
            "evidence_kind": _evidence_kind(str(tool_name), safe_args),
        }
        if not failed and not blocked:
            evidence_seed = f"{self.session_id}:{tool_call_id}:{tool_name}:{args_hash}:{result_hash}"
            metadata["evidence_id"] = f"EVD-{_sha256(evidence_seed)[:24]}"

        return self._append(
            self._make_event(
                stage="TOOL_CALL",
                action="tool_result",
                status="FAIL" if failed or blocked else "PASS",
                input_summary=f"tool={tool_name};arg_keys={','.join(metadata['arg_keys'])}",
                output_summary=f"result_chars={len(result_text)};blocked={bool(blocked)}",
                error="Tool call failed or was blocked" if failed or blocked else None,
                duration_seconds=duration_seconds,
                metadata=metadata,
            )
        )

    def list_evidence(self, kind: Optional[str] = None) -> list[dict[str, str]]:
        evidence: list[dict[str, str]] = []
        with self._lock:
            if not self.trace_path.exists():
                return evidence
            for line in self.trace_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                metadata = event.get("metadata") or {}
                evidence_id = metadata.get("evidence_id")
                evidence_kind = metadata.get("evidence_kind")
                if not evidence_id or (kind is not None and evidence_kind != kind):
                    continue
                evidence.append(
                    {
                        "evidence_id": str(evidence_id),
                        "kind": str(evidence_kind or "other"),
                        "tool_name": str(metadata.get("tool_name") or ""),
                    }
                )
        return evidence

    def record_completion_validation(
        self,
        *,
        claim_types: list[str],
        bindings: Mapping[str, list[str]],
        passed: bool,
        issue_count: int,
    ) -> dict[str, Any]:
        return self._append(
            self._make_event(
                stage="FINALIZE",
                action="validate_completion_claims",
                status="PASS" if passed else "FAIL",
                output_summary=(
                    f"claims={len(claim_types)};bindings={len(bindings)};issues={issue_count}"
                ),
                error="Completion claims were not evidence-bound" if not passed else None,
                metadata={
                    "claim_types": list(claim_types),
                    "bindings": {str(key): list(value) for key, value in bindings.items()},
                    "issue_count": int(issue_count),
                },
            )
        )

    def run_qa0(self) -> dict[str, Any]:
        issues: list[str] = []
        evidence_ids: set[str] = set()
        with self._lock:
            try:
                lines = self.trace_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                lines = []
                issues.append(f"trace read failed: {type(exc).__name__}")

            for index, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    issues.append(f"line {index}: invalid JSON")
                    continue
                missing = sorted(_REQUIRED_EVENT_FIELDS - set(event))
                if missing:
                    issues.append(f"line {index}: missing fields {missing}")
                    continue
                if event.get("stage") != "TOOL_CALL" or event.get("status") != "PASS":
                    continue
                metadata = event.get("metadata") or {}
                for field_name in ("tool_name", "tool_call_id", "args_hash", "result_hash", "evidence_id"):
                    if not metadata.get(field_name):
                        issues.append(f"line {index}: missing {field_name}")
                evidence_id = metadata.get("evidence_id")
                if evidence_id:
                    if evidence_id in evidence_ids:
                        issues.append(f"line {index}: duplicate evidence_id {evidence_id}")
                    evidence_ids.add(evidence_id)

            result = {"passed": not issues, "issues": issues, "evidence_count": len(evidence_ids)}
            self._append(
                self._make_event(
                    stage="QA_0",
                    action="validate_trace",
                    status="PASS" if not issues else "FAIL",
                    output_summary=f"issues={len(issues)};evidence={len(evidence_ids)}",
                    error="Trace validation failed" if issues else None,
                    metadata=result,
                )
            )
            return result
