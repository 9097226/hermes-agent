"""Deterministic governance policy for tool calls.

The policy is deliberately pure: it classifies a tool call without executing
it, prompting a user, or logging raw argument values. Runtime code decides how
to satisfy ``REQUIRE_APPROVAL`` decisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class RiskLevel(str, Enum):
    P0 = "P0"
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"
    P5 = "P5"


class GovernanceAction(str, Enum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    BLOCK = "block"


@dataclass(frozen=True)
class GovernanceDecision:
    action: GovernanceAction
    risk: RiskLevel
    rule_id: str
    reason: str


_READ_ONLY_TOOLS = frozenset(
    {
        "read_file",
        "search_files",
        "session_search",
        "web_search",
        "web_extract",
        "browser_snapshot",
        "browser_console",
        "browser_get_images",
    }
)

_EXTERNAL_COMMUNICATION_TOOLS = frozenset(
    {
        "send_message",
        "send_email",
        "email_send",
        "message_send",
        "sms_send",
        "post_message",
    }
)

_DESTRUCTIVE_TOKENS = frozenset(
    {"delete", "destroy", "drop", "erase", "purge", "remove", "revoke", "terminate", "wipe"}
)
_DEPLOYMENT_TOKENS = frozenset(
    {"deploy", "publish", "release", "promote", "rollout", "ship"}
)
_FINANCIAL_TOKENS = frozenset(
    {"buy", "charge", "checkout", "pay", "payment", "purchase", "refund", "transfer", "withdraw"}
)
_HIGH_RISK_FIELDS = ("action", "operation", "op", "method", "mode")
_TIER0_FETCH_TOOLS = frozenset(
    {"web_search", "web_extract", "http_request", "read_url", "fetch_url"}
)
_DETERMINISTIC_EXECUTION_TOOLS = frozenset({"terminal", "execute_code", "code_execution"})


def _tokens(value: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", value.lower()) if token}


def _operation_tokens(args: Mapping[str, Any]) -> tuple[set[str], str | None]:
    for field_name in _HIGH_RISK_FIELDS:
        value = args.get(field_name)
        if isinstance(value, str):
            return _tokens(value), field_name
    return set(), None


def classify_tool_call(tool_name: str, args: Mapping[str, Any] | None) -> GovernanceDecision:
    """Classify a tool call without inspecting free-form content fields.

    Only the tool name and explicit operation fields are considered. This
    avoids false positives such as blocking a message merely because its body
    contains the word "delete", and avoids leaking argument values into logs.
    """
    normalized_name = str(tool_name or "").strip().lower()
    safe_args = args if isinstance(args, Mapping) else {}

    if normalized_name == "terminal":
        return GovernanceDecision(
            GovernanceAction.ALLOW,
            RiskLevel.P4,
            "delegated.terminal_approval",
            "Terminal commands are enforced by the existing command approval layer.",
        )

    name_tokens = _tokens(normalized_name)
    operation_tokens, operation_field = _operation_tokens(safe_args)
    combined = name_tokens | operation_tokens

    if normalized_name in _EXTERNAL_COMMUNICATION_TOOLS:
        return GovernanceDecision(
            GovernanceAction.REQUIRE_APPROVAL,
            RiskLevel.P5,
            "p5.external_communication",
            "External communication can create an irreversible third-party side effect.",
        )

    if combined & _FINANCIAL_TOKENS:
        return GovernanceDecision(
            GovernanceAction.REQUIRE_APPROVAL,
            RiskLevel.P5,
            "p5.financial_action",
            "A financial operation was identified from the tool or operation name.",
        )

    if combined & _DEPLOYMENT_TOKENS:
        return GovernanceDecision(
            GovernanceAction.REQUIRE_APPROVAL,
            RiskLevel.P5,
            "p5.deployment_action",
            "A deployment or publication operation requires explicit approval.",
        )

    if combined & _DESTRUCTIVE_TOKENS:
        source = f"the '{operation_field}' field" if operation_field else "the tool name"
        return GovernanceDecision(
            GovernanceAction.REQUIRE_APPROVAL,
            RiskLevel.P5,
            "p5.destructive_action",
            f"A destructive operation was identified from {source}.",
        )

    if normalized_name in _READ_ONLY_TOOLS or normalized_name.startswith(("read_", "list_", "get_", "search_")):
        return GovernanceDecision(
            GovernanceAction.ALLOW,
            RiskLevel.P1,
            "allow.read_only",
            "Read-only tool call.",
        )

    return GovernanceDecision(
        GovernanceAction.ALLOW,
        RiskLevel.P3,
        "allow.standard_tool",
        "No deterministic P5 rule matched.",
    )


class GovernanceController:
    """Per-turn deterministic routing and delegation limits."""

    def __init__(self, max_delegated_children: int = 3):
        self.max_delegated_children = max(1, int(max_delegated_children))
        self.reset_for_turn()

    def reset_for_turn(self) -> None:
        self._tier0_attempted = False
        self._delegated_children = 0
        self._route = "llm_only"
        self._route_satisfied = True

    def configure_route(self, recommended_path: str) -> None:
        normalized = str(recommended_path or "llm_only").strip().lower()
        self._route = normalized
        self._route_satisfied = normalized not in {"code_only", "code_then_llm"}

    @property
    def route_satisfied(self) -> bool:
        return self._route_satisfied

    def before_call(self, tool_name: str, args: Mapping[str, Any] | None) -> GovernanceDecision:
        normalized_name = str(tool_name or "").strip().lower()
        safe_args = args if isinstance(args, Mapping) else {}

        if not self._route_satisfied:
            if normalized_name in _DETERMINISTIC_EXECUTION_TOOLS:
                self._route_satisfied = True
            elif normalized_name.startswith("browser_") or normalized_name == "delegate_task":
                return GovernanceDecision(
                    GovernanceAction.BLOCK,
                    RiskLevel.P2,
                    "router.code_first_required",
                    "The engine selected a code-first route; deterministic execution is required before browser or delegation tools.",
                )

        if normalized_name.startswith("browser_") and not self._tier0_attempted:
            return GovernanceDecision(
                GovernanceAction.BLOCK,
                RiskLevel.P2,
                "router.tier0_required",
                "Browser use requires a Tier 0 search or extraction attempt first.",
            )

        if normalized_name in _TIER0_FETCH_TOOLS:
            self._tier0_attempted = True

        if normalized_name == "delegate_task":
            tasks = safe_args.get("tasks")
            child_count = len(tasks) if isinstance(tasks, list) and tasks else 1
            if self._delegated_children + child_count > self.max_delegated_children:
                return GovernanceDecision(
                    GovernanceAction.BLOCK,
                    RiskLevel.P4,
                    "delegation.turn_limit",
                    (
                        "Delegation blocked: this turn would exceed the deterministic "
                        f"limit of {self.max_delegated_children} delegated children."
                    ),
                )
            self._delegated_children += child_count

        return classify_tool_call(normalized_name, safe_args)
