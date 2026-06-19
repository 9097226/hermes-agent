"""
Comprehensive stress test for the Hermes verification layer.

Tests every verifier across multiple scenarios:
- Normal path: correct operations
- Error path: expected failures detected
- Edge cases: empty results, malformed input, boundary conditions
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# Setup
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agent.verifier import (
    run_tool_verification, get_failed_verifications, format_verification_summary,
    compute_result_checksum, Verdict, VerificationResult
)

tmpdir = Path(tempfile.mkdtemp())
pass_count = 0
fail_count = 0

def check(name: str, condition: bool, detail: str = ""):
    global pass_count, fail_count
    if condition:
        pass_count += 1
        print(f"  ✅ {name}")
    else:
        fail_count += 1
        print(f"  ❌ {name}: {detail}")

print("=" * 60)
print("VERIFICATION LAYER STRESS TEST")
print("=" * 60)

# ====================================================================
# 1. write_file verification
# ====================================================================
print("\n--- write_file verification ---")

# 1a: File exists after write
f = tmpdir / "exists.txt"
f.write_text("hello world")
results = run_tool_verification("write_file", {"path": str(f)}, "written", tmpdir)
failed = get_failed_verifications(results)
check("write_file: file exists -> PASS", len(failed) == 0)

# 1b: File doesn't exist
results = run_tool_verification("write_file", {"path": str(tmpdir / "ghost.txt")}, "written", tmpdir)
failed = get_failed_verifications(results)
check("write_file: missing file -> FAIL", len(failed) >= 1)

# 1c: No path in args
results = run_tool_verification("write_file", {}, "written", tmpdir)
check("write_file: no path arg -> SKIPPED",
      all(r.verdict != Verdict.FAIL for r in results))

# ====================================================================
# 2. code_execution verification
# ====================================================================
print("\n--- code_execution verification ---")

# 2a: Clean execution
results = run_tool_verification("execute_code", {"code": "print(1+1)"}, "2", tmpdir)
failed = get_failed_verifications(results)
check("code_exec: clean -> PASS", len(failed) == 0)

# 2b: Python traceback
results = run_tool_verification("execute_code", {},
    "Traceback (most recent call last):\n  File '<stdin>', line 1\nNameError: name 'x' is not defined",
    tmpdir)
failed = get_failed_verifications(results)
check("code_exec: NameError -> FAIL detected", len(failed) >= 1)

# 2c: SyntaxError
results = run_tool_verification("execute_code", {},
    "  File '<stdin>', line 1\n    if True print(1)\n            ^\nSyntaxError: invalid syntax",
    tmpdir)
failed = get_failed_verifications(results)
check("code_exec: SyntaxError -> FAIL detected", len(failed) >= 1)

# 2d: ImportError / ModuleNotFoundError
results = run_tool_verification("execute_code", {},
    "Traceback (most recent call last):\nModuleNotFoundError: No module named 'nonexistent'",
    tmpdir)
failed = get_failed_verifications(results)
check("code_exec: ImportError -> FAIL detected", len(failed) >= 1)

# 2e: Command not found
results = run_tool_verification("execute_code", {},
    "bash: imaginary_command: command not found", tmpdir)
failed = get_failed_verifications(results)
check("code_exec: command not found -> FAIL detected", len(failed) >= 1)

# 2f: Permission denied
results = run_tool_verification("execute_code", {},
    "Permission denied: /etc/shadow", tmpdir)
failed = get_failed_verifications(results)
check("code_exec: permission denied -> FAIL detected", len(failed) >= 1)

# 2g: Segfault
results = run_tool_verification("execute_code", {},
    "Segmentation fault (core dumped)", tmpdir)
failed = get_failed_verifications(results)
check("code_exec: segfault -> FAIL detected", len(failed) >= 1)

# ====================================================================
# 3. file_edit verification
# ====================================================================
print("\n--- file_edit verification ---")

# 3a: Successful edit (actually replace the text)
edit_file = tmpdir / "edit_test.txt"
edit_file.write_text("line1\nline2\nold_content\nline4\n")
# Actually perform the edit to simulate a real tool execution
content = edit_file.read_text()
new_content = content.replace("old_content", "new_content")
edit_file.write_text(new_content)
results = run_tool_verification("edit_file",
    {"path": str(edit_file), "oldText": "old_content", "newText": "new_content"},
    "edit applied", tmpdir)
failed = get_failed_verifications(results)
check("file_edit: existing file -> PASS", len(failed) == 0)

# 3b: File doesn't exist
results = run_tool_verification("edit_file",
    {"path": str(tmpdir / "noexist.txt"), "oldText": "x"},
    "edit applied", tmpdir)
failed = get_failed_verifications(results)
check("file_edit: missing target -> FAIL", len(failed) >= 1)

# 3c: Old text still present (edit not applied)
bad_edit = tmpdir / "bad_edit.txt"
bad_edit.write_text("this text should have been changed but wasn't\n")
results = run_tool_verification("edit_file",
    {"path": str(bad_edit), "oldText": "this text should have been changed but wasn't"},
    "edit applied", tmpdir)
failed = get_failed_verifications(results)
check("file_edit: oldText still present -> FAIL", len(failed) >= 1)

# ====================================================================
# 4. web_search verification
# ====================================================================
print("\n--- web_search verification ---")

# 4a: Normal results
results = run_tool_verification("web_search",
    {"query": "python"},
    "Python is a programming language...", tmpdir)
failed = get_failed_verifications(results)
check("web_search: normal -> PASS", len(failed) == 0)

# 4b: Empty results
results = run_tool_verification("web_search", {"query": "xyzzy123nonexistent"}, "", tmpdir)
failed = get_failed_verifications(results)
check("web_search: empty -> FAIL detected", len(failed) >= 1)

# 4c: HTTP error in results
results = run_tool_verification("web_search", {"query": "test"},
    "429 too many requests. Please try again later.", tmpdir)
failed = get_failed_verifications(results)
check("web_search: 429 error -> FAIL detected", len(failed) >= 1)

# 4d: 503 error
results = run_tool_verification("web_search", {"query": "test"},
    "503 service unavailable", tmpdir)
failed = get_failed_verifications(results)
check("web_search: 503 error -> FAIL detected", len(failed) >= 1)

# ====================================================================
# 5. git operation detection (via terminal)
# ====================================================================
print("\n--- git operation verification ---")

# 5a: Normal git
results = run_tool_verification("terminal",
    {"command": "git status"},
    "On branch main\nnothing to commit, working tree clean", tmpdir)
failed = get_failed_verifications(results)
check("git: clean -> PASS", len(failed) == 0)

# 5b: Git fatal error
results = run_tool_verification("terminal",
    {"command": "git pull"},
    "fatal: not a git repository (or any of the parent directories): .git", tmpdir)
failed = get_failed_verifications(results)
check("git: fatal error -> FAIL detected", len(failed) >= 1)

# 5c: Merge conflict
results = run_tool_verification("terminal",
    {"command": "git merge feature"},
    "Auto-merging file.py\nCONFLICT (content): Merge conflict in file.py\nAutomatic merge failed", tmpdir)
failed = get_failed_verifications(results)
check("git: merge conflict -> FAIL detected", len(failed) >= 1)

# 5d: Non-git command (should not trigger git check)
results = run_tool_verification("terminal",
    {"command": "echo hello"},
    "hello", tmpdir)
failed = get_failed_verifications(results)
check("terminal: non-git command -> PASS (no false positive)", len(failed) == 0)

# ====================================================================
# 6. Checksum stability
# ====================================================================
print("\n--- checksum stability ---")

# 6a: Same inputs -> same checksum
c1 = compute_result_checksum("write_file", {"path": "/tmp/test.txt"}, "written")
c2 = compute_result_checksum("write_file", {"path": "/tmp/test.txt"}, "written")
check("checksum: identical inputs -> identical hash", c1 == c2)

# 6b: Different inputs -> different checksum
c3 = compute_result_checksum("write_file", {"path": "/tmp/other.txt"}, "written")
check("checksum: different path -> different hash", c1 != c3)

# ====================================================================
# 7. Summary formatting
# ====================================================================
print("\n--- summary formatting ---")

summary = format_verification_summary(results)
check("summary: contains header", "VERIFICATION SUMMARY" in summary)
check("summary: non-empty", len(summary) > 50)

# ====================================================================
# 8. Edge cases
# ====================================================================
print("\n--- edge cases ---")

# 8a: Tool with no registered verifiers
results = run_tool_verification("unknown_tool", {}, "result", tmpdir)
check("unknown tool: returns empty (no crash)", len(results) == 0)

# 8b: Verifier exception doesn't crash dispatch
results = run_tool_verification("write_file",
    {"path": None}, "result", tmpdir)
check("write_file with None path: no crash", isinstance(results, list))

# 8c: Very large result (truncation for checksum)
huge_result = "x" * 100000
c = compute_result_checksum("terminal", {"cmd": "cat"}, huge_result)
check("checksum: huge result doesn't crash", len(c) > 0)

# ====================================================================
# 9. Cross-tool consistency (simulated history)
# ====================================================================
print("\n--- cross-tool consistency ---")

from agent.verifier import verify_consistency_across_calls

# 9a: Write then read
calls = [
    ("write_file", {"path": "/tmp/a.txt"}, "written"),
    ("read_file", {"path": "/tmp/a.txt"}, "content"),
]
results = verify_consistency_across_calls(calls)
check("consistency: write+read same file -> no error", isinstance(results, list))

# 9b: Output completeness
from agent.verifier import verify_output_completeness
r = verify_output_completeness(json.dumps({"name": "test", "status": "ok"}), ["name", "status"])
check("completeness: all fields present -> PASS", r.verdict == Verdict.PASS)

r = verify_output_completeness(json.dumps({"name": "test"}), ["name", "status"])
check("completeness: missing field -> FAIL", r.verdict == Verdict.FAIL)

r = verify_output_completeness("not json", ["name"])
check("completeness: non-JSON -> SKIPPED", r.verdict == Verdict.SKIPPED)

# ====================================================================
# Report
# ====================================================================
print()
print("=" * 60)
total = pass_count + fail_count
print(f"RESULTS: {pass_count}/{total} passed, {fail_count} failed")
print("=" * 60)

if fail_count > 0:
    sys.exit(1)
else:
    print("ALL TESTS PASSED ✅")
