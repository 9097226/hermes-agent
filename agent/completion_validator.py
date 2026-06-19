"""Deterministic completion-claim and behavior-commitment enforcement."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List

from agent.governance_trace import GovernanceTraceStore


_NEGATION_RE = re.compile(
    r"\b(?:not|never|didn['’]t|couldn['’]t|unable)\b|(?:未完成|没有完成|无法完成|尚未)",
    re.IGNORECASE,
)
_CLAIM_PATTERNS = (
    ("test", re.compile(r"\b(?:all\s+)?tests?\s+(?:passed|succeeded|are\s+passing)\b|测试[^。.!?]{0,30}通过", re.IGNORECASE)),
    ("external", re.compile(r"\b(?:sent|deployed|published|paid|transferred)\b|(?:已)?(?:发送|部署|发布|付款|转账)(?:了|完成)?", re.IGNORECASE)),
    ("mutation", re.compile(r"\b(?:updated|modified|fixed|implemented|created|wrote|changed)\b|(?:已)?(?:修改|修复|实现|创建|写入|更新)(?:了|完成|好)?", re.IGNORECASE)),
    ("generic", re.compile(r"\b(?:done|completed|finished)\b|(?:已完成|完成了|搞定|做好了|改好了)", re.IGNORECASE)),
)
_COMMITMENT_RE = re.compile(r"\b(?:I\s+will|I['’]ll|we\s+will)\b|(?:我会|我将|接下来我会|后续我会)", re.IGNORECASE)


@dataclass
class CompletionValidation:
    passed: bool
    response: str
    claims: List[dict] = field(default_factory=list)
    bindings: Dict[str, List[str]] = field(default_factory=dict)
    issues: List[dict] = field(default_factory=list)


class CompletionValidator:
    def __init__(self, trace_store: GovernanceTraceStore):
        self.trace_store = trace_store

    @staticmethod
    def _extract_claims(response: str) -> list[dict]:
        claims: list[dict] = []
        segments = [segment.strip() for segment in re.split(r"(?<=[。.!?])\s*|\n+", response) if segment.strip()]
        for index, segment in enumerate(segments):
            if _NEGATION_RE.search(segment):
                continue
            for claim_type, pattern in _CLAIM_PATTERNS:
                if pattern.search(segment):
                    claim_id = "CLM-" + hashlib.sha256(
                        f"{index}:{claim_type}:{segment}".encode("utf-8", errors="replace")
                    ).hexdigest()[:20]
                    claims.append({"claim_id": claim_id, "type": claim_type})
                    break
        return claims

    def validate(
        self,
        response: str,
        *,
        qa0_passed: bool,
        route_satisfied: bool = True,
    ) -> CompletionValidation:
        original = str(response or "")
        claims = self._extract_claims(original)
        evidence = self.trace_store.list_evidence()
        evidence_by_kind: dict[str, list[str]] = {}
        for item in evidence:
            evidence_by_kind.setdefault(item["kind"], []).append(item["evidence_id"])

        bindings: dict[str, list[str]] = {}
        issues: list[dict] = []
        for claim in claims:
            required_kind = claim["type"]
            if required_kind == "generic":
                candidates = [item["evidence_id"] for item in evidence]
                required_kind_label = "any"
            else:
                candidates = evidence_by_kind.get(required_kind, [])
                required_kind_label = required_kind
            if candidates:
                bindings[claim["claim_id"]] = sorted(set(candidates))
            else:
                issues.append(
                    {
                        "claim_id": claim["claim_id"],
                        "claim_type": claim["type"],
                        "required_kind": required_kind_label,
                        "reason": "no matching verified evidence",
                    }
                )

        if not qa0_passed:
            issues.append(
                {
                    "claim_id": None,
                    "claim_type": "governance",
                    "required_kind": "qa0",
                    "reason": "QA-0 did not pass",
                }
            )

        if not route_satisfied:
            issues.append(
                {
                    "claim_id": None,
                    "claim_type": "routing",
                    "required_kind": "code_route",
                    "reason": "deterministic code-first route was not satisfied",
                }
            )

        passed = not issues
        if not passed:
            safe_response = (
                "[系统强制] 完成状态：未验证。引擎拦截了无法绑定到确定性证据的完成声明。"
                f"缺少或无效的证据检查共 {len(issues)} 项。"
            )
        else:
            safe_response = original
            if claims:
                bound_ids = {item for values in bindings.values() for item in values}
                safe_response = (
                    f"[系统强制] 完成声明已绑定到 {len(bound_ids)} 条确定性证据。\n"
                    + safe_response
                )
            if _COMMITMENT_RE.search(original):
                safe_response = "[行为承诺] 以下未来行动尚未执行。\n" + safe_response

        self.trace_store.record_completion_validation(
            claim_types=[claim["type"] for claim in claims],
            bindings=bindings,
            passed=passed,
            issue_count=len(issues),
        )
        return CompletionValidation(
            passed=passed,
            response=safe_response,
            claims=claims,
            bindings=bindings,
            issues=issues,
        )
