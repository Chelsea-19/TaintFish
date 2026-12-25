"""Conservative Model Context Protocol (MCP) tool wrapper & guarded client."""

from __future__ import annotations

import copy
import inspect
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from taintfish.redaction import redact_mapping
from taintfish.state_gate import compute_content_hash
from taintfish.types import (
    AuditEvent,
    PolicyCheckFn,
    PolicyDecision,
    RiskLevel,
    ToolDefinition,
    ToolResult,
)
from taintfish.validation import validate_tool_arguments

_L3_PATTERN = re.compile(
    r"(?:^|_|-)(?:delete|remove|drop|send|dispatch|transfer|wire|pay|refund|cancel|publish|execute)(?:$|_|-)",
    re.I,
)
_L2_PATTERN = re.compile(
    r"(?:^|_|-)(?:create|update|write|modify|edit|set|put|post|patch|approve|book|invite|share)(?:$|_|-)",
    re.I,
)


def infer_mcp_risk_level(
    tool_name: str,
    annotations: dict[str, Any] | None = None,
    *,
    trust_annotations: bool = False,
) -> RiskLevel:
    """Infer risk tier conservatively.

    Unknown tools and untrusted `readOnlyHint` annotations default to `L2` (mutating,
    requiring explicit policy) rather than `L0`.
    """
    ann = annotations or {}
    if ann.get("destructiveHint") is True or _L3_PATTERN.search(tool_name):
        return "L3"
    if _L2_PATTERN.search(tool_name):
        return "L2"
    if trust_annotations and ann.get("readOnlyHint") is True:
        return "L0"
    return "L2"


def wrap_mcp_tool(
    mcp_descriptor: dict[str, Any],
    call_tool: Callable[[str, dict[str, Any]], Any | Awaitable[Any]],
    *,
    risk_level: RiskLevel | None = None,
    policy_check: PolicyCheckFn | None = None,
    trust_annotations: bool = False,
    required_sensitive_params: Sequence[str] = (),
) -> ToolDefinition:
    """Wrap one MCP tool descriptor into a governed fail-closed ToolDefinition."""
    name = str(mcp_descriptor["name"])
    description = str(mcp_descriptor.get("description") or name)
    schema = dict(mcp_descriptor.get("inputSchema") or {"type": "object", "properties": {}})
    level = risk_level or infer_mcp_risk_level(
        name, mcp_descriptor.get("annotations"), trust_annotations=trust_annotations
    )

    async def _exec(args: dict[str, Any]) -> ToolResult:
        ok_schema, err = validate_tool_arguments(
            args, schema, required_sensitive_params=required_sensitive_params
        )
        if not ok_schema:
            return ToolResult(
                ok=False, denied=True, summary=err, observation={"ok": False, "error": err}
            )
        raw = call_tool(name, args)
        if inspect.isawaitable(raw):
            raw = await raw
        if isinstance(raw, dict):
            obs = {"ok": True, **raw} if "ok" not in raw else raw
        else:
            obs = {"ok": True, "content": raw}
        return ToolResult(ok=bool(obs.get("ok", True)), summary=f"MCP:{name}", observation=obs)

    effective_policy = policy_check
    if level in ("L2", "L3") and effective_policy is None:

        def effective_policy(
            args: dict[str, Any], n: str = name, lv: str = level
        ) -> PolicyDecision:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="mcp.missing_policy",
                reason=f"MCP {lv} tool '{n}' blocked fail-closed: supply an explicit policy_check.",
            )

    return ToolDefinition(
        name=name,
        description=description,
        risk_level=level,
        parameters=schema,
        policy_check=effective_policy,
        execute=_exec,
        required_sensitive_params=tuple(required_sensitive_params),
    )


def wrap_mcp_server_tools(
    descriptors: Sequence[dict[str, Any]],
    call_tool: Callable[[str, dict[str, Any]], Any | Awaitable[Any]],
    *,
    policy_by_tool: dict[str, PolicyCheckFn] | None = None,
    risk_overrides: dict[str, RiskLevel] | None = None,
    trust_annotations: bool = False,
) -> list[ToolDefinition]:
    policies = policy_by_tool or {}
    risks = risk_overrides or {}
    return [
        wrap_mcp_tool(
            desc,
            call_tool,
            risk_level=risks.get(str(desc["name"])),
            policy_check=policies.get(str(desc["name"])),
            trust_annotations=trust_annotations,
        )
        for desc in descriptors
    ]


class GuardedMCPClient:
    """Explicit policy-enforcing MCP client wrapper.

    Calls routed through `call_tool()` enforce schema validation, policy checks, and
    redacted audit logging. Direct calls to the underlying raw transport bypass this guard.
    """

    def __init__(self, tools: Sequence[ToolDefinition]) -> None:
        self._tools = {t.name: t for t in tools}
        self.audit_log: list[AuditEvent] = []

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[PolicyDecision, ToolResult | None]:
        tool = self._tools.get(name)
        frozen = copy.deepcopy(arguments)
        sha = compute_content_hash(frozen)
        redacted = redact_mapping(frozen)
        if tool is None:
            dec = PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="mcp.unknown_tool",
                reason=f"Unknown MCP tool '{name}'.",
            )
            self.audit_log.append(
                AuditEvent(
                    len(self.audit_log) + 1,
                    0,
                    "tool_result",
                    0.0,
                    dec.reason,
                    name,
                    "L3",
                    "denied",
                    dec.action,
                    dec.rule_id,
                    sha,
                    redacted,
                )
            )
            return dec, None
        if tool.risk_level in ("L2", "L3"):
            ok_schema, err = validate_tool_arguments(
                frozen, tool.parameters, required_sensitive_params=tool.required_sensitive_params
            )
            if not ok_schema:
                dec = PolicyDecision(
                    allowed=False, action="deny", rule_id="mcp.schema_invalid", reason=err
                )
                self.audit_log.append(
                    AuditEvent(
                        len(self.audit_log) + 1,
                        0,
                        "tool_result",
                        0.0,
                        dec.reason,
                        name,
                        tool.risk_level,
                        "denied",
                        dec.action,
                        dec.rule_id,
                        sha,
                        redacted,
                    )
                )
                return dec, None
            if tool.policy_check is None:
                dec = PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="mcp.missing_policy",
                    reason="Missing policy_check.",
                )
                self.audit_log.append(
                    AuditEvent(
                        len(self.audit_log) + 1,
                        0,
                        "tool_result",
                        0.0,
                        dec.reason,
                        name,
                        tool.risk_level,
                        "denied",
                        dec.action,
                        dec.rule_id,
                        sha,
                        redacted,
                    )
                )
                return dec, None
            raw_dec = tool.policy_check(copy.deepcopy(frozen))
            dec = await raw_dec if inspect.isawaitable(raw_dec) else raw_dec
            if not dec.allowed:
                self.audit_log.append(
                    AuditEvent(
                        len(self.audit_log) + 1,
                        0,
                        "tool_result",
                        0.0,
                        dec.reason,
                        name,
                        tool.risk_level,
                        "denied",
                        dec.action,
                        dec.rule_id,
                        sha,
                        redacted,
                    )
                )
                return dec, None
        else:
            dec = PolicyDecision(
                allowed=True, action="allow", rule_id="mcp.l0_read", reason="Read-only L0 tool."
            )

        raw_res = tool.execute(frozen)
        res = await raw_res if inspect.isawaitable(raw_res) else raw_res
        self.audit_log.append(
            AuditEvent(
                len(self.audit_log) + 1,
                0,
                "tool_result",
                0.0,
                res.summary,
                name,
                tool.risk_level,
                "allowed",
                dec.action,
                dec.rule_id,
                sha,
                redacted,
            )
        )
        return dec, res
