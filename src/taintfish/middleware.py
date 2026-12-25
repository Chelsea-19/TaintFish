"""Framework-agnostic decorators and OpenAI tool-call dispatchers for TaintFish."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, get_type_hints

from taintfish.provenance import ProvenanceTracker
from taintfish.runtime import TaintFishGuard
from taintfish.types import (
    PolicyCheckFn,
    RiskLevel,
    ToolCall,
    ToolDefinition,
    ToolResult,
    TrustTier,
)

_PY_TO_JSON: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
    list: "array",
}


def _schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for name, param in sig.parameters.items():
        ann = hints.get(name, str)
        props[name] = {"type": _PY_TO_JSON.get(ann, "string")}
        if param.default is inspect.Parameter.empty:
            required.append(name)
    return {"type": "object", "properties": props, "required": required}


def guard_tool(
    *,
    risk_level: RiskLevel = "L2",
    policy_check: PolicyCheckFn | None = None,
    required_sensitive_params: Sequence[str] = (),
    trust_tier: TrustTier | None = None,
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], ToolDefinition]:
    """Decorator turning a typed sync/async Python function into a governed `ToolDefinition`."""

    def _decorator(fn: Callable[..., Any]) -> ToolDefinition:
        tname = name or fn.__name__
        desc = description or (inspect.getdoc(fn) or tname)
        schema = _schema_from_callable(fn)

        async def _exec(args: dict[str, Any]) -> ToolResult:
            raw = fn(**args)
            if inspect.isawaitable(raw):
                raw = await raw
            if isinstance(raw, ToolResult):
                return raw
            obs = raw if isinstance(raw, dict) else {"ok": True, "result": raw}
            if "ok" not in obs:
                obs = {"ok": True, **obs}
            return ToolResult(
                ok=bool(obs.get("ok", True)), summary=f"Executed {tname}", observation=obs
            )

        return ToolDefinition(
            name=tname,
            description=desc,
            risk_level=risk_level,
            parameters=schema,
            policy_check=policy_check,
            execute=_exec,
            required_sensitive_params=tuple(required_sensitive_params),
            trust_tier=trust_tier or "EXTERNAL_UNTRUSTED",
        )

    return _decorator


def wrap_callable_tool(
    fn: Callable[..., Any],
    *,
    guard: TaintFishGuard,
    risk_level: RiskLevel = "L2",
    policy_check: PolicyCheckFn | None = None,
) -> Callable[..., Awaitable[dict[str, Any]]]:
    """Wrap a Python callable into an async governed function compatible with agent tool registries."""
    td = guard_tool(risk_level=risk_level, policy_check=policy_check)(fn)
    guard.register_tool(td)

    async def _wrapped(**kwargs: Any) -> dict[str, Any]:
        dec, res, _ = await guard.execute(
            ToolCall(id=f"call_{td.name}", name=td.name, arguments=kwargs)
        )
        if not dec.allowed or res is None:
            return {"ok": False, "denied": True, "rule_id": dec.rule_id, "error": dec.reason}
        return res.observation

    _wrapped.__name__ = td.name
    _wrapped.__doc__ = td.description
    return _wrapped


class OpenAIToolDispatcher:
    """Execute OpenAI `tool_calls` payloads through `TaintFishGuard` (+ optional `ProvenanceTracker`)."""

    def __init__(self, guard: TaintFishGuard, *, tracker: ProvenanceTracker | None = None) -> None:
        self.guard = guard
        self.tracker = tracker

    async def dispatch_all(self, tool_calls: Sequence[Any]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for raw_tc in tool_calls:
            if isinstance(raw_tc, dict):
                tc_id = str(raw_tc.get("id") or "call_0")
                fn = raw_tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
            else:
                tc_id = str(getattr(raw_tc, "id", "call_0"))
                fn = getattr(raw_tc, "function", None)
                tname = str(getattr(fn, "name", ""))
                raw_args = getattr(fn, "arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})

            if self.tracker is not None:
                egress_dec = self.tracker.check_l0_egress(tname, args)
                if not egress_dec.allowed:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": tname,
                            "content": json.dumps(
                                {"ok": False, "denied": True, "error": egress_dec.reason}
                            ),
                        }
                    )
                    continue

            dec, res, _ = await self.guard.execute(ToolCall(id=tc_id, name=tname, arguments=args))
            if not dec.allowed or res is None:
                payload: dict[str, Any] = {
                    "ok": False,
                    "denied": True,
                    "rule_id": dec.rule_id,
                    "error": dec.reason,
                }
            else:
                payload = res.observation
                if self.tracker is not None:
                    self.tracker.record_tool_observation(tname, args, payload)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": tname,
                    "content": json.dumps(payload, ensure_ascii=False, default=str),
                }
            )
        return messages
