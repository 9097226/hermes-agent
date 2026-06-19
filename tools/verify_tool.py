"""
Verify Tool for Hermes Agent — exposes verification capabilities to the LLM.

This tool gives the LLM access to independent, non-LLM verification checks
that it can invoke instead of relying on self-assessment.

Key design decision: the LLM can request verification, but the checks
themselves are deterministic — they don't go through the LLM's judgment.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from tools.registry import registry, tool_error, tool_result

logger = logging.getLogger(__name__)


def _check_file_exists(path: str) -> Dict[str, Any]:
    """Deterministic: check if a file exists and report its stats."""
    p = Path(path)
    if not p.is_absolute():
        p = Path.cwd() / p

    if not p.exists():
        return {"exists": False, "error": f"File not found: {p}"}

    stat = p.stat()
    return {
        "exists": True,
        "path": str(p),
        "size_bytes": stat.st_size,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "modified": stat.st_mtime,
    }


def _check_test_run(command: str, cwd: Optional[str] = None) -> Dict[str, Any]:
    """Deterministic: run a test command and report pass/fail count."""
    import subprocess
    import re

    workdir = Path(cwd) if cwd else Path.cwd()

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = result.stdout + "\n" + result.stderr

        # Parse common test output patterns
        passed = 0
        failed = 0
        errors = 0

        # pytest pattern
        pytest_match = re.search(r'(\d+)\s+passed', output)
        if pytest_match:
            passed = int(pytest_match.group(1))

        pytest_fail = re.search(r'(\d+)\s+failed', output)
        if pytest_fail:
            failed = int(pytest_fail.group(1))

        pytest_err = re.search(r'(\d+)\s+error', output)
        if pytest_err:
            errors = int(pytest_err.group(1))

        # Jest pattern
        jest_match = re.search(r'Tests:\s+(\d+)\s+passed.*?(\d+)\s+failed', output)
        if jest_match:
            passed = int(jest_match.group(1))
            failed = int(jest_match.group(2))

        return {
            "exit_code": result.returncode,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "all_passed": result.returncode == 0 and failed == 0,
            "output_preview": output[-2000:] if len(output) > 2000 else output,
        }
    except subprocess.TimeoutExpired:
        return {"error": "Test execution timed out (120s)", "all_passed": False}
    except Exception as e:
        return {"error": str(e), "all_passed": False}


def _check_schema_validation(data_str: str, schema_type: str = "json") -> Dict[str, Any]:
    """Deterministic: validate data against structural schema."""
    try:
        if schema_type == "json":
            parsed = json.loads(data_str)
            return {
                "valid": True,
                "type": type(parsed).__name__,
                "keys": list(parsed.keys()) if isinstance(parsed, dict) else None,
                "length": len(parsed) if isinstance(parsed, (list, dict, str)) else None,
            }
        else:
            return {"valid": False, "error": f"Unknown schema type: {schema_type}"}
    except json.JSONDecodeError as e:
        return {"valid": False, "error": f"JSON parse error: {e}"}


def _check_diff(before_path: str, after_path: str) -> Dict[str, Any]:
    """Deterministic: compute diff between two files."""
    import difflib

    bp = Path(before_path)
    ap = Path(after_path)

    if not bp.exists():
        return {"error": f"Before file not found: {bp}"}
    if not ap.exists():
        return {"error": f"After file not found: {ap}"}

    before_lines = bp.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    after_lines = ap.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)

    diff = list(difflib.unified_diff(before_lines, after_lines, fromfile=str(bp), tofile=str(ap)))

    added = sum(1 for line in diff if line.startswith('+') and not line.startswith('+++'))
    removed = sum(1 for line in diff if line.startswith('-') and not line.startswith('---'))

    return {
        "has_changes": len(diff) > 0,
        "lines_added": added,
        "lines_removed": removed,
        "diff_preview": "".join(diff[:200]) if diff else "No changes",
    }


def _check_skill_contract(skill_name: str) -> Dict[str, Any]:
    """Check if a skill has a verification contract and its status."""
    try:
        from agent.skill_contract import load_contract, ContractStatus
        from hermes_constants import get_skills_dir

        skills_dir = get_skills_dir()
        skill_path = skills_dir / skill_name

        if not skill_path.exists():
            return {"error": f"Skill directory not found: {skill_path}", "has_contract": False}

        contract = load_contract(skill_path)
        return {
            "skill_name": skill_name,
            "has_contract": contract.status != ContractStatus.MISSING,
            "contract_status": contract.status.value,
            "version": contract.version,
            "has_input_schema": bool(contract.input_schema.required_fields),
            "has_output_schema": bool(contract.output_schema.expected_fields),
            "has_test_cases": len(contract.test_cases) > 0,
            "success_rate": contract.success_rate,
            "parse_errors": contract.parse_errors,
        }
    except ImportError:
        return {"error": "Skill contract system not available", "has_contract": False}
    except Exception as e:
        return {"error": str(e), "has_contract": False}


# ---------------------------------------------------------------------------
# Main handler
# ---------------------------------------------------------------------------

def verify_handler(args: dict) -> str:
    """
    Run independent, deterministic verification checks.

    Available checks:
      - file_exists: Verify a file was created/modified
      - test_run: Run tests and report pass/fail
      - schema: Validate JSON/YAML/CSV structure
      - diff: Compare two files
      - skill_contract: Check skill verification status
    """

    check_type = args.get("check", args.get("type", ""))

    if check_type == "file_exists":
        result = _check_file_exists(args.get("path", ""))
        return tool_result(result)

    elif check_type == "test_run":
        command = args.get("command", "")
        if not command:
            return tool_error("test_run requires 'command' parameter")
        result = _check_test_run(command, args.get("cwd"))
        return tool_result(result)

    elif check_type == "schema":
        data = args.get("data", "")
        schema_type = args.get("schema_type", "json")
        result = _check_schema_validation(data, schema_type)
        return tool_result(result)

    elif check_type == "diff":
        result = _check_diff(
            args.get("before", args.get("before_path", "")),
            args.get("after", args.get("after_path", ""))
        )
        return tool_result(result)

    elif check_type == "skill_contract":
        result = _check_skill_contract(args.get("skill_name", ""))
        return tool_result(result)

    else:
        return tool_error(
            f"Unknown check type: {check_type}. "
            "Available: file_exists, test_run, schema, diff, skill_contract"
        )


# Register this tool with the central registry
registry.register(
    name="verify",
    toolset="development",
    schema={
        "name": "verify",
        "description": (
            "Run independent verification checks. These checks are DETERMINISTIC "
            "(not LLM judgment). Use this INSTEAD of self-assessing whether a "
            "task was completed correctly. Available checks:\n"
            "- file_exists: Check if a file was created (path)\n"
            "- test_run: Run test suite and count pass/fail (command, cwd)\n"
            "- schema: Validate JSON/YAML structure (data, schema_type)\n"
            "- diff: Compare two files (before, after)\n"
            "- skill_contract: Check if a skill has verification contracts (skill_name)\n"
            "\nCRITICAL: After any file write, code change, or task completion, "
            "call verify to CHECK your work instead of just saying 'done'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "check": {
                    "type": "string",
                    "enum": ["file_exists", "test_run", "schema", "diff", "skill_contract"],
                    "description": "Type of verification to run"
                },
                "path": {
                    "type": "string",
                    "description": "File path to check (for file_exists)"
                },
                "command": {
                    "type": "string",
                    "description": "Test command to run (for test_run)"
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory (for test_run)"
                },
                "data": {
                    "type": "string",
                    "description": "Data string to validate (for schema)"
                },
                "schema_type": {
                    "type": "string",
                    "enum": ["json", "yaml"],
                    "description": "Schema format (for schema)"
                },
                "before": {
                    "type": "string",
                    "description": "Path to original file (for diff)"
                },
                "after": {
                    "type": "string",
                    "description": "Path to modified file (for diff)"
                },
                "skill_name": {
                    "type": "string",
                    "description": "Skill name to check (for skill_contract)"
                },
            },
            "required": ["check"]
        }
    },
    handler=verify_handler,
    check_fn=None,
    description="Run deterministic verification checks (not LLM self-assessment)",
    emoji="✅",
)
