"""
Skill Contract System for Hermes Agent.

Addresses the "Markdown-as-skill" anti-pattern: when skills are plain text
with no formal semantics, they are subject to LLM misinterpretation,
non-deterministic application, and silent decay.

A Skill Contract wraps a Markdown SKILL.md with:
    1. Input/output schema (what does it consume/produce?)
    2. Verification hooks (how do we know it was applied correctly?)
    3. Test cases (can the skill's guidance be validated?)
    4. Version/lineage (did it improve or just change?)

This turns skills from "prompts" into "contracts" — their application can
be verified independently of LLM self-assessment.

Contract format:
    contract.yaml  (alongside SKILL.md in the skill directory)

Example:
    skills/data-science/data-cleaning/
    ├── SKILL.md        # Human-readable guidance (unchanged)
    └── contract.yaml   # Machine-readable contract (new)
"""

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import yaml

logger = logging.getLogger(__name__)


class ContractStatus(Enum):
    VALID = "valid"
    BROKEN = "broken"       # Contract file exists but is malformed
    MISSING = "missing"     # No contract file (skill is plain Markdown)
    UNTESTED = "untested"   # Contract exists but tests haven't been run


@dataclass
class SkillInputSchema:
    """What does the skill expect as input?"""
    required_fields: List[str] = field(default_factory=list)
    optional_fields: List[str] = field(default_factory=list)
    field_types: Dict[str, str] = field(default_factory=dict)  # field_name -> python_type
    description: str = ""


@dataclass
class SkillOutputSchema:
    """What does the skill produce?"""
    expected_fields: List[str] = field(default_factory=list)
    field_types: Dict[str, str] = field(default_factory=dict)
    success_indicators: List[str] = field(default_factory=list)  # Patterns in output indicating success
    failure_indicators: List[str] = field(default_factory=list)  # Patterns indicating failure
    description: str = ""


@dataclass
class SkillContract:
    """Machine-readable contract for a skill."""
    name: str
    version: str
    skill_path: Path
    contract_path: Path
    status: ContractStatus = ContractStatus.MISSING

    # Schema
    input_schema: SkillInputSchema = field(default_factory=SkillInputSchema)
    output_schema: SkillOutputSchema = field(default_factory=SkillOutputSchema)

    # Verification
    verification_hooks: List[str] = field(default_factory=list)
    test_cases: List[Dict[str, Any]] = field(default_factory=list)

    # Metadata
    last_verified: str = ""
    verification_count: int = 0
    failure_count: int = 0
    success_rate: float = 1.0

    # Load error details
    parse_errors: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Contract loading
# ---------------------------------------------------------------------------


def load_contract(skill_dir: Path) -> SkillContract:
    """
    Load a skill contract from a skill directory.

    Looks for contract.yaml next to SKILL.md.
    Returns a SkillContract with status=MISSING if no contract exists.
    """

    skill_md = skill_dir / "SKILL.md"
    contract_yaml = skill_dir / "contract.yaml"

    if not skill_md.exists():
        return SkillContract(
            name=skill_dir.name,
            version="0.0.0",
            skill_path=skill_dir,
            contract_path=contract_yaml,
            status=ContractStatus.MISSING,
            parse_errors=[f"No SKILL.md found in {skill_dir}"]
        )

    if not contract_yaml.exists():
        return SkillContract(
            name=skill_dir.name,
            version="0.0.0",
            skill_path=skill_dir,
            contract_path=contract_yaml,
            status=ContractStatus.MISSING
        )

    # Parse contract
    try:
        raw = yaml.safe_load(contract_yaml.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        return SkillContract(
            name=skill_dir.name,
            version="0.0.0",
            skill_path=skill_dir,
            contract_path=contract_yaml,
            status=ContractStatus.BROKEN,
            parse_errors=[f"YAML parse error: {e}"]
        )

    if not isinstance(raw, dict):
        return SkillContract(
            name=skill_dir.name,
            version="0.0.0",
            skill_path=skill_dir,
            contract_path=contract_yaml,
            status=ContractStatus.BROKEN,
            parse_errors=["Contract YAML is not a mapping"]
        )

    # Parse input schema
    input_raw = raw.get("input", {})
    input_schema = SkillInputSchema(
        required_fields=input_raw.get("required", []),
        optional_fields=input_raw.get("optional", []),
        field_types=input_raw.get("types", {}),
        description=input_raw.get("description", "")
    )

    # Parse output schema
    output_raw = raw.get("output", {})
    output_schema = SkillOutputSchema(
        expected_fields=output_raw.get("expected_fields", []),
        field_types=output_raw.get("types", {}),
        success_indicators=output_raw.get("success_indicators", []),
        failure_indicators=output_raw.get("failure_indicators", []),
        description=output_raw.get("description", "")
    )

    # Parse verification
    verification = raw.get("verification", {})
    verification_hooks = verification.get("hooks", [])
    test_cases = verification.get("test_cases", [])

    # Parse stats
    stats = raw.get("stats", {})
    last_verified = stats.get("last_verified", "")
    verification_count = stats.get("verification_count", 0)
    failure_count = stats.get("failure_count", 0)
    success_rate = stats.get("success_rate", 1.0)

    return SkillContract(
        name=skill_dir.name,
        version=raw.get("version", "0.0.0"),
        skill_path=skill_dir,
        contract_path=contract_yaml,
        status=ContractStatus.VALID,
        input_schema=input_schema,
        output_schema=output_schema,
        verification_hooks=verification_hooks,
        test_cases=test_cases,
        last_verified=last_verified,
        verification_count=verification_count,
        failure_count=failure_count,
        success_rate=success_rate
    )


# ---------------------------------------------------------------------------
# Contract verification
# ---------------------------------------------------------------------------


def verify_skill_output(
    contract: SkillContract,
    tool_results: List[Tuple[str, dict, str]]
) -> Tuple[bool, List[str]]:
    """
    Verify that tool output matches the skill's output contract.

    Returns (passed, failure_messages).
    """

    if contract.status != ContractStatus.VALID:
        return False, [f"Contract status is {contract.status.value}"]

    failures: List[str] = []

    # Check success indicators
    if contract.output_schema.success_indicators:
        all_output = " ".join(r for _, _, r in tool_results)
        found_success = False
        for indicator in contract.output_schema.success_indicators:
            if indicator.lower() in all_output.lower():
                found_success = True
                break
        if not found_success:
            failures.append(
                f"No success indicator found in output. "
                f"Expected one of: {contract.output_schema.success_indicators}"
            )

    # Check failure indicators (these should NOT be present)
    if contract.output_schema.failure_indicators:
        all_output = " ".join(r for _, _, r in tool_results)
        for indicator in contract.output_schema.failure_indicators:
            if indicator.lower() in all_output.lower():
                failures.append(
                    f"Failure indicator '{indicator}' found in output"
                )

    # Check expected output fields
    for tool_name, args, result in tool_results:
        try:
            parsed = json.loads(result)
            if isinstance(parsed, dict):
                for field in contract.output_schema.expected_fields:
                    if field not in parsed:
                        failures.append(f"Expected field '{field}' missing from {tool_name} output")
        except (json.JSONDecodeError, TypeError):
            pass

    passed = len(failures) == 0
    return passed, failures


def verify_skill_input(
    contract: SkillContract,
    user_message: str
) -> Tuple[bool, List[str]]:
    """
    Check if user message provides all required input fields for the skill.
    Returns (has_all_required, missing_fields).
    """

    if contract.status != ContractStatus.VALID:
        return False, [f"Contract status is {contract.status.value}"]

    missing = []
    for field in contract.input_schema.required_fields:
        # Simple heuristic: is the field name mentioned?
        if field.lower() not in user_message.lower():
            missing.append(field)

    return len(missing) == 0, missing


# ---------------------------------------------------------------------------
# Contract-aware skill loading
# ---------------------------------------------------------------------------


def get_contract_status_for_dir(skills_base: Path) -> Dict[str, ContractStatus]:
    """
    Scan all skill directories and return their contract status.

    Returns {skill_name: ContractStatus}.
    """

    statuses: Dict[str, ContractStatus] = {}
    if not skills_base.exists():
        return statuses

    for skill_dir in sorted(skills_base.iterdir()):
        if not skill_dir.is_dir():
            continue
        contract = load_contract(skill_dir)
        statuses[skill_dir.name] = contract.status

    return statuses


def get_contract_quality_report(skills_base: Path) -> str:
    """
    Generate a human-readable report on skill contract coverage.

    This is designed to be injected into the system prompt so the LLM
    knows which skills have formal verification and which don't.
    """

    statuses = get_contract_status_for_dir(skills_base)
    total = len(statuses)
    if total == 0:
        return "No skills found."

    valid = sum(1 for s in statuses.values() if s == ContractStatus.VALID)
    missing = sum(1 for s in statuses.values() if s == ContractStatus.MISSING)
    broken = sum(1 for s in statuses.values() if s == ContractStatus.BROKEN)

    lines = [
        f"Skill Contract Coverage: {valid}/{total} validated, {missing} unvalidated, {broken} broken",
        "",
        "Validated skills (output is independently verifiable):",
    ]

    for name, status in sorted(statuses.items()):
        if status == ContractStatus.VALID:
            lines.append(f"  ✅ {name}")

    if missing > 0:
        lines.append("")
        lines.append("Unvalidated skills (LLM self-assessment only — USE WITH CAUTION):")
        for name, status in sorted(statuses.items()):
            if status == ContractStatus.MISSING:
                lines.append(f"  ⚠️ {name}")

    if broken > 0:
        lines.append("")
        lines.append("Broken contracts (DO NOT USE):")
        for name, status in sorted(statuses.items()):
            if status == ContractStatus.BROKEN:
                lines.append(f"  ❌ {name}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Contract generation helper
# ---------------------------------------------------------------------------


def generate_contract_template(skill_name: str, skill_dir: Path) -> str:
    """
    Generate a contract.yaml template for a skill that doesn't have one.

    This is a starting point — the developer fills in the details.
    """

    template = f"""# Contract for skill: {skill_name}
# This file verifies that the skill was applied correctly.
# Fill in the fields below to enable independent verification.

version: "0.1.0"

# What does this skill expect as input?
input:
  description: "What the user must provide"
  required: []
  optional: []
  types: {{}}

# What should the output look like?
output:
  description: "What the skill produces"
  expected_fields: []
  types: {{}}
  success_indicators: []
  failure_indicators: []

# How do we verify the skill worked?
verification:
  hooks: []
  test_cases: []

# Auto-generated stats (do not edit manually)
stats:
  last_verified: ""
  verification_count: 0
  failure_count: 0
  success_rate: 1.0
"""
    return template


def bootstrap_contract(skill_dir: Path) -> Optional[Path]:
    """Create a contract.yaml template if none exists."""

    contract_path = skill_dir / "contract.yaml"
    if contract_path.exists():
        return None

    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return None

    template = generate_contract_template(skill_dir.name, skill_dir)
    contract_path.write_text(template, encoding="utf-8")
    logger.info("Bootstrapped contract template: %s", contract_path)
    return contract_path
