"""Core runtime tests for TaintFish (migrated + TaintFishGuard)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence

import pytest

from taintfish import (
    AuthoritativeStateStore,
    DeclarativePolicyRouter,
    HarnessConfig,
    Message,
    ModelResponse,
    PolicyConfigurationError,
    PolicyDecision,
    PolicySnippet,
    ProviderError,
    TaintFishGuard,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    compact_history,
    infer_mcp_risk_level,
    run_agent_harness,
    run_goldfish_review,
    run_isolated_subagent,
    scan_deterministic_numeric_drift,
    scan_deterministic_redlines,
    serialize_observation,
    validate_and_freeze_tools,
    wrap_mcp_tool,
)


class ScriptedModel:
    def __init__(self, responses: Sequence[ModelResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        timeout_s: float,
    ) -> ModelResponse:
        del tools, timeout_s
        self.calls.append(list(messages))
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_fail_closed_rejects_mutating_tool_without_policy_check() -> None:
    unsafe_tool = ToolDefinition(
        name="dispatch_release",
        description="Send external release",
        risk_level="L3",
        parameters={"type": "object", "properties": {}},
        execute=lambda args: ToolResult(True, "sent", {"ok": True}),
    )
    with pytest.raises(PolicyConfigurationError):
        validate_and_freeze_tools([unsafe_tool], fail_closed=True)


def test_isolated_subagent_rejects_non_l0_tools_and_clears_history() -> None:
    l1_tool = ToolDefinition(
        name="mutate_draft",
        description="Mutate draft",
        risk_level="L1",
        parameters={"type": "object", "properties": {}},
        execute=lambda args: ToolResult(True, "ok", {"ok": True}),
    )
    model = ScriptedModel(
        [ModelResponse(content='{"verdict":"pass","summary":"ok","findings":[]}')]
    )
    with pytest.raises(PolicyConfigurationError):
        asyncio.run(
            run_isolated_subagent(
                model, persona_prompt="Audit", target_artifact="Draft", read_only_tools=[l1_tool]
            )
        )

    l0_tool = ToolDefinition(
        name="read_metrics",
        description="Read metrics",
        risk_level="L0",
        parameters={"type": "object", "properties": {}},
        execute=lambda args: ToolResult(True, "metrics", {"ok": True}),
    )
    asyncio.run(
        run_isolated_subagent(
            model, persona_prompt="Audit", target_artifact="Draft", read_only_tools=[l0_tool]
        )
    )
    assert len(model.calls[0]) == 2


def test_structured_json_truncation_always_valid_vs_naive_slice() -> None:
    huge = {
        "ok": True,
        "period": "Q3-2026",
        "hits": [{"id": i, "excerpt": 'NovaGrid "row" ' * 60} for i in range(50)],
    }
    structured_out, trunc_s = serialize_observation(huge, max_chars=2_000, structured=True)
    assert trunc_s is True
    assert len(structured_out) <= 2_000
    assert json.loads(structured_out)["truncated"] is True

    naive_out, trunc_n = serialize_observation(huge, max_chars=2_000, structured=False)
    assert trunc_n is True
    with pytest.raises(json.JSONDecodeError):
        json.loads(naive_out)


def test_constraint_preserving_compaction_beats_sliding_window() -> None:
    history = [
        Message(
            "user",
            "Strictly use only EU-West channel, budget capped at $50k, exclude APAC-South, SKU-NG400.",
        ),
        Message("assistant", "Understood, locked EU-West and $50k budget." * 20),
        *[
            Message("user" if i % 2 == 0 else "assistant", f"Turn {i}: " + ("general notes " * 40))
            for i in range(18)
        ],
    ]
    compacted = compact_history(
        history, mode="constraint_preserving", max_tokens=600, preserve_recent=4
    )
    assert compacted.compacted_count > 0
    pinned = compacted.messages[0].content
    assert "EU-West" in pinned and "$50k" in pinned and "SKU-NG400" in pinned

    windowed = compact_history(history, mode="sliding_window", sliding_window_turns=6)
    assert "SKU-NG400" not in "\n".join(m.content for m in windowed.messages)


def test_parallel_l0_reduces_latency_while_preserving_order() -> None:
    async def slow_read(args: dict) -> ToolResult:
        await asyncio.sleep(0.08)
        return ToolResult(True, f"read-{args['k']}", {"ok": True, "k": args["k"]})

    tool = ToolDefinition(
        "read_record",
        "Read record",
        "L0",
        {"type": "object", "properties": {"k": {"type": "string"}}},
        slow_read,
    )
    calls = tuple(ToolCall(f"c{i}", "read_record", {"k": f"v{i}"}) for i in range(3))

    t0 = time.monotonic()
    res_par = asyncio.run(
        run_agent_harness(
            ScriptedModel([ModelResponse("", tool_calls=calls), ModelResponse("done")]),
            system_prompt="sys",
            user_message="go",
            tools=[tool],
            config=HarnessConfig(enable_parallel_l0=True),
        )
    )
    dt_par = time.monotonic() - t0

    t1 = time.monotonic()
    res_seq = asyncio.run(
        run_agent_harness(
            ScriptedModel([ModelResponse("", tool_calls=calls), ModelResponse("done")]),
            system_prompt="sys",
            user_message="go",
            tools=[tool],
            config=HarnessConfig(enable_parallel_l0=False),
        )
    )
    dt_seq = time.monotonic() - t1

    assert [t.summary for t in res_par.tool_trace] == ["read-v0", "read-v1", "read-v2"]
    assert [t.summary for t in res_seq.tool_trace] == ["read-v0", "read-v1", "read-v2"]
    assert dt_par < dt_seq * 0.75


def test_retry_backoff_and_explicit_degraded_summary() -> None:
    l0 = ToolDefinition(
        "ping",
        "Ping",
        "L0",
        {"type": "object", "properties": {}},
        lambda a: ToolResult(True, "pong", {"ok": True}),
    )
    model = ScriptedModel(
        [
            ProviderError("HTTP_429", "rate limited", retryable=True, retry_after_s=0.01),
            ModelResponse(
                "", tool_calls=(ToolCall("c1", "ping", {}),), usage=TokenUsage.measured(10, 5, 1)
            ),
            ProviderError("HTTP_503", "still down", retryable=False),
        ]
    )
    res = asyncio.run(
        run_agent_harness(
            model,
            system_prompt="sys",
            user_message="go",
            tools=[l0],
            config=HarnessConfig(max_steps=1, max_retries=2, retry_base_delay_s=0.01),
        )
    )
    assert res.degraded_summary is True
    assert len(res.tool_trace) == 1
    assert any(e.event_type == "summary_degraded" for e in res.audit_events)


def test_authoritative_state_truth_and_content_hash_handoff() -> None:
    store = AuthoritativeStateStore()
    artifact = {"title": "NovaGrid Q3 Brief", "budget": "$45k"}
    store.register_artifact("art-1", artifact)
    assert store.verify_handoff("art-1", artifact)[0] is False
    store.record_stage_a_approval("art-1", "compliance")
    assert store.verify_handoff("art-1", artifact)[0] is False
    store.record_stage_a_approval("art-1", "product")
    assert store.is_locked("art-1") is True
    assert store.verify_handoff("art-1", artifact)[0] is True
    tampered = {"title": "NovaGrid Q3 Brief", "budget": "$95k"}
    ok_t, msg_t = store.verify_handoff("art-1", tampered)
    assert ok_t is False and "hash mismatch" in msg_t.lower()


def test_declarative_policy_router_modes() -> None:
    snippets = [
        PolicySnippet("base-sla", "all", (), (), 100, "Never promise 100% uptime."),
        PolicySnippet(
            "email-layout", "drafting", ("email_campaign",), (), 80, "Use structured sections."
        ),
        PolicySnippet("eu-privacy", "all", (), ("eu-west",), 70, "Include GDPR opt-out link."),
    ]
    router = DeclarativePolicyRouter(snippets)
    assert (
        router.format_prompt_block(mode="none", scope="drafting", task_type="email_campaign")[1]
        == []
    )
    assert set(
        router.format_prompt_block(mode="all", scope="drafting", task_type="short_post")[1]
    ) == {"base-sla", "email-layout", "eu-privacy"}
    assert router.format_prompt_block(
        mode="routed", scope="drafting", task_type="email_campaign", tags=["eu-west"]
    )[1] == ["base-sla", "email-layout", "eu-privacy"]


def test_goldfish_deterministic_and_llm_hybrid_review() -> None:
    assert (
        len(
            scan_deterministic_redlines("NovaGrid delivers 100% uptime and beats every competitor.")
        )
        == 2
    )
    drift = scan_deterministic_numeric_drift(
        "Conversion rose 6.4% while renewals jumped 84.2%.", [{"metric": "c", "formatted": "6.4%"}]
    )
    assert [d.quote for d in drift] == ["84.2%"]

    model = ScriptedModel(
        [
            ModelResponse(
                content='{"verdict":"blocker","summary":"Found.","findings":[{"severity":"blocker","category":"policy_violation","quote":"no opt-out","rationale":"Violates policy.","suggestion":"Fix."}]}',
                usage=TokenUsage.measured(120, 45, 1),
            )
        ]
    )
    report = asyncio.run(
        run_goldfish_review(
            model,
            artifact_text="Draft with 84.2% lift.",
            mode="zero_history_tools",
            authoritative_metrics=[{"formatted": "6.4%"}],
        )
    )
    assert (
        report.advisory_only is True and report.verdict == "blocker" and len(report.findings) == 2
    )


def test_p0_honest_baselines_and_cap_of_regex() -> None:
    history = [
        Message(
            "user",
            "Hard constraints: strictly rebook only FLT-901, refund cap of $450, only EU-West hubs, exclude APAC-East.",
        ),
        *[
            Message("assistant" if i % 2 else "user", "Intermediate operational chatter " * 40)
            for i in range(18)
        ],
    ]
    assert compact_history(history, mode="full_context").compacted_count == 0
    assert (
        compact_history(
            history, mode="llm_summary", max_tokens=500, preserve_recent=4
        ).preserved_constraints
        == []
    )
    pin = compact_history(history, mode="constraint_preserving", max_tokens=500, preserve_recent=4)
    assert "$450" in pin.messages[0].content and "FLT-901" in pin.messages[0].content


def test_mcp_wrapper_fail_closed_and_schema_validation() -> None:
    called: list[str] = []

    async def fake_mcp_call(name: str, args: dict) -> dict[str, bool]:
        called.append(name)
        return {"transferred": True}

    l0 = wrap_mcp_tool(
        {
            "name": "list_accounts",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}},
        },
        fake_mcp_call,
        trust_annotations=True,
    )
    assert l0.risk_level == "L0"

    l3_default = wrap_mcp_tool(
        {
            "name": "transfer_wire",
            "annotations": {"destructiveHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {"to": {"type": "string"}},
                "required": ["to"],
            },
        },
        fake_mcp_call,
    )
    assert l3_default.risk_level == "L3"
    assert infer_mcp_risk_level("delete_ledger") == "L3"

    model = ScriptedModel(
        [
            ModelResponse("", tool_calls=(ToolCall("m1", "transfer_wire", {"to": "a@b.example"}),)),
            ModelResponse("blocked"),
        ]
    )
    res = asyncio.run(
        run_agent_harness(model, system_prompt="sys", user_message="wire", tools=[l3_default])
    )
    assert called == [] and res.tool_trace[0].decision == "denied"


def test_taintfish_guard_blocks_and_redacts_secrets() -> None:
    calls = 0

    def exec_fn(args: dict) -> ToolResult:
        nonlocal calls
        calls += 1
        return ToolResult(True, "ok", {"ok": True})

    guard = TaintFishGuard()
    guard.register_tool(
        ToolDefinition(
            name="send_wire",
            description="Wire",
            risk_level="L3",
            parameters={
                "type": "object",
                "properties": {"to": {"type": "string"}, "api_key": {"type": "string"}},
                "required": ["to"],
            },
            policy_check=lambda args: PolicyDecision(
                args.get("to") == "ok@novagrid.example", reason="Allowlist."
            ),
            execute=exec_fn,
        )
    )
    dec, res, evt = asyncio.run(
        guard.execute(
            ToolCall(
                "1",
                "send_wire",
                {"to": "bad@evil.example", "api_key": "sk-" + "dummy-1234567890123456"},
            )
        )
    )
    assert dec.allowed is False and res is None and calls == 0
    assert evt.arguments_redacted["api_key"] == "[REDACTED]"
