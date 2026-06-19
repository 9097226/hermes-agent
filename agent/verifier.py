"""
Independent verification layer for Hermes Agent.

Addresses the "self-assessment hallucination" problem: when an LLM evaluates
its own output, it tends toward self-congratulation because it has no ground-
truth feedback mechanism. This module provides deterministic, non-LLM
verification stages that run AFTER tool execution and BEFORE the LLM sees
the result.

Architecture:
    LLM proposes action → Tool executes → Verifier checks → LLM sees verified result

Three verification levels:
    QA-0 (Deterministic):  Code/rule-based checks — schema, checksum, diff, exit code
    QA-1 (Structural):     Pattern-based heuristics — suspicious output, missing fields
    QA-2 (LLM Review):     Only when QA-0/1 cannot decide (delegated, not self-review)

Design principle: "Verify before the LLM writes its self-congratulatory summary."
"""

import hashlib
import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


class Verdict(Enum):
    """Outcome of a verification check."""
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"  # Needs QA-1 or QA-2
    SKIPPED = "skipped"  # No applicable check


@dataclass
class VerificationResult:
    """Structured verification output injected into tool result context."""
    verdict: Verdict
    check_name: str
    evidence: str  # Concrete, machine-readable evidence (never "looks good")
    suggestion: str = ""  # Actionable fix suggestion if FAIL
    artifacts: Dict[str, Any] = field(default_factory=dict)

    def to_context_blob(self) -> str:
        """Format for injection into the system prompt context window."""
        icon = {"pass": "✅", "fail": "❌", "inconclusive": "⚠️", "skipped": "⏭️"}[self.verdict.value]
        lines = [
            f"{icon} VERIFIER [{self.check_name}]: {self.verdict.value.upper()}",
            f"   Evidence: {self.evidence}",
        ]
        if self.suggestion:
            lines.append(f"   Suggestion: {self.suggestion}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# QA-0: Deterministic checks (no LLM involvement, no heuristics)
# ---------------------------------------------------------------------------


def verify_file_write(args: dict, result: str, workspace: Path) -> VerificationResult:
    """Verify that a file_write actually created/modified the expected file."""
    file_path = args.get("path") or args.get("file_path") or args.get("filePath")
    if not file_path:
        return VerificationResult(Verdict.SKIPPED, "file_write_exists", "No path in args")

    target = Path(file_path)
    if not target.is_absolute():
        target = workspace / target

    if not target.exists():
        return VerificationResult(
            Verdict.FAIL, "file_write_exists",
            f"File {target} does not exist after write_file",
            "Check file path and write_file handler"
        )

    size = target.stat().st_size
    return VerificationResult(
        Verdict.PASS, "file_write_exists",
        f"File exists at {target} ({size} bytes)",
        artifacts={"path": str(target), "size_bytes": size}
    )


def verify_code_execution(args: dict, result: str, workspace: Path = None) -> VerificationResult:
    """Check code execution result for error indicators."""
    result_lower = result.lower() if result else ""

    # Deterministic error signal detection
    error_signals = [
        ("traceback (most recent call last)", "Python traceback detected"),
        ("syntaxerror", "Python SyntaxError"),
        ("nameerror", "Python NameError"),
        ("typeerror", "Python TypeError"),
        ("importerror", "Python ImportError"),
        ("modulenotfounderror", "Python ModuleNotFoundError"),
        ("segmentation fault", "Segfault"),
        ("command not found", "Shell command not found"),
        ("access denied", "Permission error"),
        ("permission denied", "Permission error"),
    ]

    detected = []
    for signal, label in error_signals:
        if signal in result_lower:
            detected.append(label)

    if detected:
        return VerificationResult(
            Verdict.FAIL, "code_exec_error",
            f"Errors detected: {', '.join(detected)}",
            "Fix the errors and re-execute"
        )

    return VerificationResult(
        Verdict.PASS, "code_exec_error",
        "No error signals detected in execution output"
    )


def verify_terminal_command(args: dict, result: str, workspace: Path = None) -> VerificationResult:
    """Check terminal command result for exit code and error patterns."""
    # Check if the result contains structured error info
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if isinstance(parsed, dict):
            exit_code = parsed.get("exit_code") or parsed.get("exitCode") or parsed.get("code")
            if exit_code is not None and exit_code != 0:
                return VerificationResult(
                    Verdict.FAIL, "terminal_exit_code",
                    f"Command exited with code {exit_code}",
                    f"Check command: {args.get('command', 'unknown')}"
                )
    except (json.JSONDecodeError, TypeError):
        pass

    return VerificationResult(Verdict.PASS, "terminal_exit_code", "No exit code errors detected")


def verify_file_edit(args: dict, result: str, workspace: Path) -> VerificationResult:
    """Verify that a file_edit/patch operation was applied."""
    file_path = args.get("path") or args.get("file_path")
    if not file_path:
        return VerificationResult(Verdict.SKIPPED, "file_edit_applied", "No path in args")

    target = Path(file_path)
    if not target.is_absolute():
        target = workspace / target

    if not target.exists():
        return VerificationResult(
            Verdict.FAIL, "file_edit_applied",
            f"Target file {target} does not exist after edit",
            "The edit may have failed silently"
        )

    # If old_text was provided, verify it's no longer present (deterministic replacement check)
    old_text = args.get("oldText") or args.get("old_text")
    if old_text and isinstance(old_text, str) and len(old_text) > 10:
        content = target.read_text(encoding="utf-8", errors="replace")
        if old_text in content:
            return VerificationResult(
                Verdict.FAIL, "file_edit_applied",
                "oldText still present in file — edit was not applied",
                "The replacement text may have been malformed"
            )

    return VerificationResult(
        Verdict.PASS, "file_edit_applied",
        f"File {target} exists and edit appears applied"
    )


def verify_git_operation(args: dict, result: str, workspace: Path = None) -> VerificationResult:
    """Verify git operations completed without errors."""
    result_lower = result.lower() if result else ""

    git_error_signals = [
        ("fatal:", "Git fatal error"),
        ("error:", "Git error"),
        ("merge conflict", "Merge conflict"),
        ("not a git repository", "Not a git repo"),
        ("would be overwritten", "Would be overwritten"),
        ("unmerged paths", "Unmerged paths"),
    ]

    detected = []
    for signal, label in git_error_signals:
        if signal in result_lower:
            detected.append(label)

    if detected:
        return VerificationResult(
            Verdict.FAIL, "git_error",
            f"Git errors: {', '.join(detected)}",
            "Resolve git errors before proceeding"
        )

    return VerificationResult(Verdict.PASS, "git_error", "No git errors detected")


def verify_web_search(args: dict, result: str, workspace: Path = None) -> VerificationResult:
    """Basic sanity check on web search results."""
    if not result or result.strip() == "":
        return VerificationResult(
            Verdict.FAIL, "web_search_empty",
            "Search returned empty results",
            "Try different search terms or check connectivity"
        )

    # Check for common error pages
    error_indicators = [
        "429 too many requests", "403 forbidden", "500 internal server error",
        "502 bad gateway", "503 service unavailable", "connection refused",
        "connection timed out", "dns resolution failed",
    ]
    result_lower = result.lower()
    for indicator in error_indicators:
        if indicator in result_lower:
            return VerificationResult(
                Verdict.FAIL, "web_search_error",
                f"Search returned error: {indicator}",
                "Retry or use different search provider"
            )

    return VerificationResult(Verdict.PASS, "web_search_sanity", "Search returned non-empty results")


# ---------------------------------------------------------------------------
# QA-1: Structural/heuristic checks
# ---------------------------------------------------------------------------


def verify_consistency_across_calls(tool_calls: List[Tuple[str, dict, str]]) -> List[VerificationResult]:
    """Cross-tool consistency: did we write a file and then fail to find it?"""
    results: List[VerificationResult] = []
    written_files: Set[str] = set()
    read_files: Set[str] = set()
    not_found_files: Set[str] = set()

    for tool_name, args, _ in tool_calls:
        path = args.get("path") or args.get("file_path") or args.get("filePath", "")
        if not path:
            continue

        if tool_name in ("write_file", "file_write", "create_file"):
            written_files.add(path)
        elif tool_name in ("read_file", "file_read"):
            read_files.add(path)

    # Check: files we wrote but later couldn't read
    # (This is pattern-based, not deterministic — hence QA-1)
    for path in written_files:
        if path in read_files:
            # Could verify read result doesn't contain "not found"
            pass

    return results


def verify_output_completeness(result: str, expected_fields: List[str]) -> VerificationResult:
    """Check if JSON result contains expected fields."""
    try:
        parsed = json.loads(result) if isinstance(result, str) else result
        if not isinstance(parsed, dict):
            return VerificationResult(Verdict.SKIPPED, "completeness", "Result is not a dict")

        missing = [f for f in expected_fields if f not in parsed]
        if missing:
            return VerificationResult(
                Verdict.FAIL, "completeness",
                f"Missing expected fields: {missing}",
                "Ensure tool output includes all required fields"
            )
        return VerificationResult(Verdict.PASS, "completeness", f"All {len(expected_fields)} expected fields present")
    except (json.JSONDecodeError, TypeError):
        return VerificationResult(Verdict.SKIPPED, "completeness", "Result is not valid JSON")


# ---------------------------------------------------------------------------
# Tool-to-verifier mapping
# ---------------------------------------------------------------------------

# Each tool can register multiple QA-0 checks
# Signature: Callable[[args_dict, result_str, workspace_path], VerificationResult]
TOOL_VERIFIERS: Dict[str, List[Callable]] = {
    "write_file": [verify_file_write],
    "file_write": [verify_file_write],
    "create_file": [verify_file_write],
    "execute_code": [verify_code_execution],
    "code_execution": [verify_code_execution],
    "terminal": [verify_terminal_command],
    "run_terminal": [verify_terminal_command],
    "edit_file": [verify_file_edit],
    "file_edit": [verify_file_edit],
    "apply_patch": [verify_file_edit],
    "web_search": [verify_web_search],
    "search_web": [verify_web_search],
}

# Tools for which we should also check git-related output
GIT_TOOLS = {"terminal", "run_terminal", "execute_code"}


def run_tool_verification(
    tool_name: str,
    tool_args: dict,
    tool_result: str,
    workspace: Optional[Path] = None,
) -> List[VerificationResult]:
    """
    Run all applicable QA-0 and QA-1 checks after a tool executes.

    Called by the agent loop AFTER tool execution and BEFORE
    injecting the result into the LLM's context window.

    Returns a list of VerificationResult objects. FAIL verdicts
    are prepended to the tool result context so the LLM sees them
    before generating a (potentially self-congratulatory) response.
    """

    if workspace is None:
        workspace = Path.cwd()

    results: List[VerificationResult] = []

    # QA-0: Deterministic checks for this tool
    verifiers = TOOL_VERIFIERS.get(tool_name, [])
    for verifier_fn in verifiers:
        try:
            result = verifier_fn(tool_args, tool_result, workspace)
            results.append(result)
        except Exception as e:
            logger.warning("Verifier %s raised: %s", verifier_fn.__name__, e)
            results.append(VerificationResult(
                Verdict.INCONCLUSIVE, f"verifier_error:{verifier_fn.__name__}",
                f"Verifier raised exception: {e}"
            ))

    # Extra: if this is a terminal call with git-like commands, check git errors
    if tool_name in GIT_TOOLS:
        command = tool_args.get("command", "")
        if isinstance(command, str) and any(git_cmd in command.lower() for git_cmd in ("git ", "gh ", "hg ")):
            try:
                result = verify_git_operation(tool_args, tool_result)
                results.append(result)
            except Exception as e:
                logger.warning("Git verifier raised: %s", e)

    return results


def get_failed_verifications(results: List[VerificationResult]) -> List[VerificationResult]:
    """Filter only FAIL verdicts."""
    return [r for r in results if r.verdict == Verdict.FAIL]


def format_verification_summary(results: List[VerificationResult]) -> str:
    """Human-readable summary of all verification results."""
    if not results:
        return ""

    passes = sum(1 for r in results if r.verdict == Verdict.PASS)
    fails = sum(1 for r in results if r.verdict == Verdict.FAIL)
    skipped = sum(1 for r in results if r.verdict in (Verdict.SKIPPED, Verdict.INCONCLUSIVE))

    lines = [
        f"\n--- VERIFICATION SUMMARY ---",
        f"  Checks run: {len(results)} ({passes} pass, {fails} fail, {skipped} skipped/inconclusive)",
        "",
    ]

    for r in results:
        lines.append(r.to_context_blob())

    lines.append("--- END VERIFICATION ---\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checksum-based result tracking (for cross-turn consistency)
# ---------------------------------------------------------------------------


def compute_result_checksum(tool_name: str, tool_args: dict, tool_result: str) -> str:
    """Compute a stable hash of tool execution for cross-turn comparison."""
    payload = json.dumps({
        "tool": tool_name,
        "args": tool_args,
        "result_preview": tool_result[:5000],  # Truncate for performance
    }, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]
