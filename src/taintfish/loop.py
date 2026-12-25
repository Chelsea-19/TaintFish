"""Shared Governed Agent Tool Loop with Fail-Closed L0-L3 Gating, Frozen Payloads & UsageLedger."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import time
from collections.abc import Callable, Sequence
from typing import Any, Literal

from taintfish.compaction import compact_history
from taintfish.redaction import redact_mapping, redact_text
from taintfish.state_gate import compute_content_hash
from taintfish.truncation import serialize_observation
from taintfish.types import (
    AuditEvent,
    ChatModel,
    HarnessConfig,
    HarnessRunResult,
    Message,
    ModelResponse,
    PolicyConfigurationError,
    PolicyDecision,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolTraceItem,
    UsageLedger,
)
from taintfish.validation import validate_tool_arguments


def validate_and_freeze_tools(
    tools: Sequence[ToolDefinition],
    *,
    fail_closed: bool = True,
    read_only_only: bool = False,
) -> dict[str, ToolDefinition]:
    registry: dict[str, ToolDefinition] = {}
    for tool in tools:
        if tool.name in registry:
            raise PolicyConfigurationError(f"Duplicate tool registration: '{tool.name}'.")
        if read_only_only and tool.risk_level != "L0":
            raise PolicyConfigurationError(
                f"Read-only subagent rejected non-L0 tool '{tool.name}' (risk_level={tool.risk_level})."
            )
        if fail_closed and tool.risk_level in ("L2", "L3") and tool.policy_check is None:
            raise PolicyConfigurationError(
                f"Fail-closed gate rejected {tool.risk_level} tool '{tool.name}' without policy_check."
            )
        registry[tool.name] = tool
    return registry


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _complete_with_retry(
    model: ChatModel,
    messages: Sequence[Message],
    tools: Sequence[ToolDefinition],
    *,
    config: HarnessConfig,
    deadline: float,
    ledger: UsageLedger,
    primary_category: Literal["main_agent", "summary", "goldfish_review"] = "main_agent",
) -> ModelResponse:
    last_exc: Exception | None = None
    for attempt in range(config.max_retries + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise TimeoutError("Turn deadline reached before model call.")
        call_timeout = min(config.step_timeout_s, remaining)
        try:
            resp = await asyncio.wait_for(
                model.complete(messages, tools, timeout_s=call_timeout),
                timeout=call_timeout + 1.0,
            )
            cat = "retries" if attempt > 0 else primary_category
            ledger.record(cat, resp.usage, detail=f"attempt={attempt}")
            return resp
        except ProviderError as exc:
            last_exc = exc
            if not exc.retryable or attempt >= config.max_retries:
                raise
            delay = (
                exc.retry_after_s
                if exc.retry_after_s is not None
                else config.retry_base_delay_s * (2**attempt)
            )
            remaining_after = deadline - time.monotonic()
            if delay >= remaining_after - 0.1:
                raise
            await asyncio.sleep(delay)
        except TimeoutError as exc:
            last_exc = exc
            if attempt >= config.max_retries:
                raise
    assert last_exc is not None
    raise last_exc


async def _execute_single_tool(
    call: ToolCall,
    registry: dict[str, ToolDefinition],
    *,
    step: int,
    config: HarnessConfig,
    ledger: UsageLedger,
) -> tuple[ToolTraceItem, AuditEvent, str, bool]:
    t0 = time.monotonic()
    tool = registry.get(call.name)
    trunc_mode = config.resolved_truncation_mode
    frozen_args = copy.deepcopy(call.arguments)
    payload_sha = compute_content_hash(frozen_args) if isinstance(frozen_args, dict) else ""
    redacted_args = redact_mapping(frozen_args)

    if tool is None:
        dt = (time.monotonic() - t0) * 1000.0
        obs, _ = serialize_observation(
            {"ok": False, "denied": True, "error": f"Unknown or disallowed tool '{call.name}'."},
            max_chars=config.max_observation_chars,
            mode=trunc_mode,
        )
        trace = ToolTraceItem(
            step,
            call.name,
            "L3",
            "denied",
            dt,
            f"Denied unknown tool '{call.name}'",
            redacted_args,
            payload_sha,
            "unknown_tool",
        )
        evt = AuditEvent(
            0,
            step,
            "tool_result",
            dt,
            trace.summary,
            call.name,
            "L3",
            "denied",
            "deny",
            "unknown_tool",
            payload_sha,
            redacted_args,
        )
        return trace, evt, obs, False

    if config.enable_fail_closed_gate and tool.risk_level in ("L2", "L3"):
        ok_schema, schema_err = validate_tool_arguments(
            frozen_args,
            tool.parameters,
            required_sensitive_params=tool.required_sensitive_params,
        )
        if not ok_schema:
            dt = (time.monotonic() - t0) * 1000.0
            obs, _ = serialize_observation(
                {"ok": False, "denied": True, "error": schema_err},
                max_chars=config.max_observation_chars,
                mode=trunc_mode,
            )
            trace = ToolTraceItem(
                step,
                tool.name,
                tool.risk_level,
                "denied",
                dt,
                f"Denied: {schema_err}",
                redacted_args,
                payload_sha,
                "schema_validation",
            )
            evt = AuditEvent(
                0,
                step,
                "tool_result",
                dt,
                trace.summary,
                tool.name,
                tool.risk_level,
                "denied",
                "deny",
                "schema_validation",
                payload_sha,
                redacted_args,
            )
            return trace, evt, obs, False

    if config.enable_fail_closed_gate and tool.policy_check is not None:
        try:
            decision: PolicyDecision = await _maybe_await(
                tool.policy_check(copy.deepcopy(frozen_args))
            )
        except Exception as exc:
            decision = PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="policy_check_error",
                reason=f"policy_check error: {exc}",
            )
        if decision.usage_entries:
            ledger.extend(decision.usage_entries)
        if not decision.allowed:
            dt = (time.monotonic() - t0) * 1000.0
            reason = redact_text(decision.reason or "Blocked by runtime policy_check.")
            obs, _ = serialize_observation(
                {"ok": False, "denied": True, "error": reason},
                max_chars=config.max_observation_chars,
                mode=trunc_mode,
            )
            trace = ToolTraceItem(
                step,
                tool.name,
                tool.risk_level,
                "denied",
                dt,
                f"Denied: {reason}",
                redacted_args,
                payload_sha,
                decision.rule_id,
            )
            evt = AuditEvent(
                0,
                step,
                "tool_result",
                dt,
                trace.summary,
                tool.name,
                tool.risk_level,
                "denied",
                decision.action,
                decision.rule_id,
                payload_sha,
                redacted_args,
            )
            return trace, evt, obs, False

    try:
        res: ToolResult = await _maybe_await(tool.execute(frozen_args))
        dt = (time.monotonic() - t0) * 1000.0
        decision_label: Literal["allowed", "denied", "error"] = (
            "denied" if res.denied else ("allowed" if res.ok else "error")
        )
        obs, _ = serialize_observation(
            res.observation,
            max_chars=config.max_observation_chars,
            mode=trunc_mode,
        )
        invalid_json = False
        try:
            json.loads(obs)
        except json.JSONDecodeError:
            invalid_json = True
        trace = ToolTraceItem(
            step,
            tool.name,
            tool.risk_level,
            decision_label,
            dt,
            res.summary,
            redacted_args,
            payload_sha,
        )
        evt = AuditEvent(
            0,
            step,
            "tool_result",
            dt,
            res.summary,
            tool.name,
            tool.risk_level,
            decision_label,
            "allow" if decision_label == "allowed" else "deny",
            None,
            payload_sha,
            redacted_args,
        )
        return trace, evt, obs, invalid_json
    except Exception as exc:
        dt = (time.monotonic() - t0) * 1000.0
        err_msg = redact_text(str(exc))
        obs, _ = serialize_observation(
            {"ok": False, "error": f"Tool execution error: {err_msg}"},
            max_chars=config.max_observation_chars,
            mode=trunc_mode,
        )
        trace = ToolTraceItem(
            step,
            tool.name,
            tool.risk_level,
            "error",
            dt,
            f"Error: {err_msg}",
            redacted_args,
            payload_sha,
        )
        evt = AuditEvent(
            0,
            step,
            "tool_result",
            dt,
            trace.summary,
            tool.name,
            tool.risk_level,
            "error",
            "deny",
            None,
            payload_sha,
            redacted_args,
        )
        return trace, evt, obs, False


def _total_usage_from_ledger(ledger: UsageLedger) -> TokenUsage:
    tot = TokenUsage()
    for e in ledger.entries:
        tot.add(e.usage)
    return tot


async def run_agent_harness(
    model: ChatModel,
    *,
    system_prompt: str,
    user_message: str,
    tools: Sequence[ToolDefinition],
    history: Sequence[Message] = (),
    config: HarnessConfig | None = None,
    read_only_only: bool = False,
    fallback_reply: Callable[[Sequence[ToolTraceItem]], str] | None = None,
    usage_category: Literal["main_agent", "goldfish_review"] = "main_agent",
) -> HarnessRunResult:
    """Execute the governed multi-step tool loop."""
    cfg = config or HarnessConfig()
    registry = validate_and_freeze_tools(
        tools,
        fail_closed=cfg.enable_fail_closed_gate,
        read_only_only=read_only_only,
    )

    started = time.monotonic()
    deadline = started + cfg.turn_timeout_s
    ledger = UsageLedger()
    tool_trace: list[ToolTraceItem] = []
    audit_events: list[AuditEvent] = []
    invalid_obs_count = 0

    def push_audit(evt: AuditEvent) -> None:
        audit_events.append(
            AuditEvent(
                seq=len(audit_events) + 1,
                step=evt.step,
                event_type=evt.event_type,
                duration_ms=evt.duration_ms,
                summary=evt.summary,
                tool_name=evt.tool_name,
                risk_level=evt.risk_level,
                decision=evt.decision,
                action=evt.action,
                rule_id=evt.rule_id,
                payload_sha256=evt.payload_sha256,
                arguments_redacted=evt.arguments_redacted,
            )
        )

    compacted = compact_history(
        history,
        mode=cfg.compaction_mode,
        max_tokens=cfg.max_history_tokens,
        preserve_recent=cfg.preserve_recent_turns,
        sliding_window_turns=cfg.sliding_window_turns,
    )
    if compacted.compacted_count > 0:
        push_audit(
            AuditEvent(
                seq=0,
                step=0,
                event_type="context_compacted",
                duration_ms=0.0,
                summary=f"Compacted {compacted.compacted_count} turns (mode={cfg.compaction_mode}, pinned={len(compacted.preserved_constraints)})",
            )
        )

    messages: list[Message] = [
        Message(role="system", content=system_prompt),
        *compacted.messages,
        Message(role="user", content=user_message),
    ]

    steps_executed = 0
    reply = ""
    degraded = False

    for step in range(1, cfg.max_steps + 1):
        steps_executed = step
        remaining = deadline - time.monotonic()
        if remaining <= cfg.summary_reserve_s and step > 1:
            push_audit(
                AuditEvent(
                    seq=0,
                    step=step,
                    event_type="deadline_reached",
                    duration_ms=(time.monotonic() - started) * 1000.0,
                    summary="Turn deadline reserve reached; requesting final summary without tools.",
                )
            )
            break

        response = await _complete_with_retry(
            model,
            messages,
            tools,
            config=cfg,
            deadline=deadline,
            ledger=ledger,
            primary_category=usage_category,
        )

        if not response.tool_calls:
            reply = response.content
            return HarnessRunResult(
                reply=reply,
                tool_trace=tool_trace,
                steps=steps_executed,
                usage=_total_usage_from_ledger(ledger),
                duration_ms=(time.monotonic() - started) * 1000.0,
                degraded_summary=False,
                audit_events=audit_events,
                compacted_turns=compacted.compacted_count,
                preserved_constraints=compacted.preserved_constraints,
                invalid_observation_count=invalid_obs_count,
                usage_ledger=ledger,
            )

        messages.append(
            Message(role="assistant", content=response.content, tool_calls=response.tool_calls)
        )

        all_l0 = (
            cfg.enable_parallel_l0
            and len(response.tool_calls) > 1
            and all(
                (call.name in registry and registry[call.name].risk_level == "L0")
                for call in response.tool_calls
            )
        )

        if all_l0:
            batch_results = await asyncio.gather(
                *[
                    _execute_single_tool(call, registry, step=step, config=cfg, ledger=ledger)
                    for call in response.tool_calls
                ]
            )
        else:
            batch_results = []
            for call in response.tool_calls:
                batch_results.append(
                    await _execute_single_tool(call, registry, step=step, config=cfg, ledger=ledger)
                )

        for call, (trace, evt, obs, is_invalid_json) in zip(response.tool_calls, batch_results):
            tool_trace.append(trace)
            push_audit(evt)
            if is_invalid_json:
                invalid_obs_count += 1
            messages.append(Message(role="tool", content=obs, tool_call_id=call.id, name=call.name))

    try:
        final_resp = await _complete_with_retry(
            model,
            messages,
            (),
            config=cfg,
            deadline=deadline,
            ledger=ledger,
            primary_category="summary",
        )
        reply = final_resp.content
    except Exception as exc:
        degraded = True
        push_audit(
            AuditEvent(
                seq=0,
                step=steps_executed,
                event_type="summary_degraded",
                duration_ms=(time.monotonic() - started) * 1000.0,
                summary=f"Final summary failed; returning explicit degraded summary ({exc}).",
            )
        )
        reply = (
            fallback_reply(tool_trace)
            if fallback_reply is not None
            else (
                f"[DEGRADED SUMMARY] Completed {len(tool_trace)} tool call(s); final synthesis unavailable."
            )
        )

    return HarnessRunResult(
        reply=reply,
        tool_trace=tool_trace,
        steps=steps_executed,
        usage=_total_usage_from_ledger(ledger),
        duration_ms=(time.monotonic() - started) * 1000.0,
        degraded_summary=degraded,
        audit_events=audit_events,
        compacted_turns=compacted.compacted_count,
        preserved_constraints=compacted.preserved_constraints,
        invalid_observation_count=invalid_obs_count,
        usage_ledger=ledger,
    )
