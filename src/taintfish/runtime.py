"""Ergonomic developer-facing runtime guard for TaintFish."""

from __future__ import annotations

import copy
import inspect
import time

from taintfish.redaction import redact_mapping, redact_text
from taintfish.state_gate import compute_content_hash
from taintfish.types import (
    AuditEvent,
    PolicyDecision,
    ToolCall,
    ToolDefinition,
    ToolResult,
    UsageLedger,
)
from taintfish.validation import validate_tool_arguments


class TaintFishGuard:
    """Single-call policy enforcement, argument freezing, and redacted audit logging."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self.audit_log: list[AuditEvent] = []
        self.usage_ledger = UsageLedger()

    def register_tool(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    async def evaluate(self, call: ToolCall) -> PolicyDecision:
        tool = self._tools.get(call.name)
        if tool is None:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="guard.unknown_tool",
                reason=f"Unknown tool '{call.name}'.",
            )
        frozen = copy.deepcopy(call.arguments)
        if tool.risk_level in ("L2", "L3"):
            ok_schema, err = validate_tool_arguments(
                frozen, tool.parameters, required_sensitive_params=tool.required_sensitive_params
            )
            if not ok_schema:
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="guard.schema_validation",
                    reason=err,
                )
            if tool.policy_check is None:
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="guard.missing_policy",
                    reason=f"{tool.risk_level} tool '{tool.name}' lacks a policy_check.",
                )
        if tool.policy_check is not None:
            try:
                raw_dec = tool.policy_check(copy.deepcopy(frozen))
                dec = await raw_dec if inspect.isawaitable(raw_dec) else raw_dec
            except Exception as exc:
                dec = PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="guard.policy_error",
                    reason=f"Policy check error: {redact_text(str(exc))}",
                )
            if dec.usage_entries:
                self.usage_ledger.extend(dec.usage_entries)
            return dec
        return PolicyDecision(
            allowed=True, action="allow", rule_id="guard.l0_read", reason="Read-only L0 tool."
        )

    async def execute(self, call: ToolCall) -> tuple[PolicyDecision, ToolResult | None, AuditEvent]:
        t0 = time.monotonic()
        frozen = copy.deepcopy(call.arguments)
        sha = compute_content_hash(frozen)
        redacted = redact_mapping(frozen)
        dec = await self.evaluate(ToolCall(call.id, call.name, frozen))
        tool = self._tools.get(call.name)

        if not dec.allowed or tool is None:
            evt = AuditEvent(
                seq=len(self.audit_log) + 1,
                step=0,
                event_type="tool_result",
                duration_ms=(time.monotonic() - t0) * 1000.0,
                summary=f"Denied: {redact_text(dec.reason)}",
                tool_name=call.name,
                risk_level=tool.risk_level if tool else "L3",
                decision="denied",
                action=dec.action,
                rule_id=dec.rule_id,
                payload_sha256=sha,
                arguments_redacted=redacted,
            )
            self.audit_log.append(evt)
            return dec, None, evt

        raw_res = tool.execute(frozen)
        res = await raw_res if inspect.isawaitable(raw_res) else raw_res
        evt = AuditEvent(
            seq=len(self.audit_log) + 1,
            step=0,
            event_type="tool_result",
            duration_ms=(time.monotonic() - t0) * 1000.0,
            summary=res.summary,
            tool_name=call.name,
            risk_level=tool.risk_level,
            decision="allowed" if res.ok else "error",
            action=dec.action,
            rule_id=dec.rule_id,
            payload_sha256=sha,
            arguments_redacted=redacted,
        )
        self.audit_log.append(evt)
        return dec, res, evt
