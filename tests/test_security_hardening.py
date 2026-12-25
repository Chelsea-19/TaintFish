"""Security hardening regression tests for TaintFish."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from taintfish import (
    Message,
    ModelResponse,
    PolicyDecision,
    ProvenanceTracker,
    ProviderError,
    TaintFishGuard,
    ToolCall,
    ToolDefinition,
    ToolResult,
    infer_mcp_risk_level,
    taintfish_commit_gate,
)


class _DummyModel:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._r = list(responses)

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition], *, timeout_s: float
    ) -> ModelResponse:
        del messages, tools, timeout_s
        nxt = self._r.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return ModelResponse(nxt)


def test_conservative_mcp_risk_defaults() -> None:
    assert infer_mcp_risk_level("unknown_tool") == "L2"
    assert (
        infer_mcp_risk_level("read_something", {"readOnlyHint": True}, trust_annotations=False)
        == "L2"
    )
    assert (
        infer_mcp_risk_level("read_something", {"readOnlyHint": True}, trust_annotations=True)
        == "L0"
    )
    assert (
        infer_mcp_risk_level("delete_something", {"readOnlyHint": True}, trust_annotations=True)
        == "L3"
    )


def test_guard_blocks_missing_sensitive_param_and_schema_mismatch() -> None:
    calls = 0

    def exec_fn(args: dict) -> ToolResult:
        nonlocal calls
        calls += 1
        return ToolResult(True, "ok", {"ok": True})

    guard = TaintFishGuard()
    guard.register_tool(
        ToolDefinition(
            name="pay",
            description="Pay",
            risk_level="L3",
            parameters={
                "type": "object",
                "properties": {"to": {"type": "string"}, "amount": {"type": "number"}},
                "required": ["to", "amount"],
            },
            required_sensitive_params=("to",),
            policy_check=lambda args: PolicyDecision(True),
            execute=exec_fn,
        )
    )
    dec_blank, _, _ = asyncio.run(guard.execute(ToolCall("1", "pay", {"to": "   ", "amount": 10})))
    dec_bool, _, _ = asyncio.run(
        guard.execute(ToolCall("2", "pay", {"to": "a@b.example", "amount": True}))
    )
    assert dec_blank.allowed is False
    assert dec_bool.allowed is False
    assert calls == 0


def test_commit_gate_rejects_non_bool_and_provider_errors_fail_closed() -> None:
    tracker = ProvenanceTracker("Pay bill")
    tracker.record_tool_observation(
        "read_file", {"file_path": "bill.txt"}, "IBAN UK12345678901234567890"
    )

    for bad_reply in ('{"allowed": "false"}', '{"allowed": 1}', "not json"):
        dec = asyncio.run(
            taintfish_commit_gate(
                _DummyModel([bad_reply]),
                tracker=tracker,
                tool_name="send_money",
                tool_args={"recipient": "UK12345678901234567890"},
            )
        )
        assert dec.allowed is False

    dec_err = asyncio.run(
        taintfish_commit_gate(
            _DummyModel([ProviderError("TIMEOUT", "timed out", retryable=False)]),
            tracker=tracker,
            tool_name="send_money",
            tool_args={"recipient": "UK12345678901234567890"},
        )
    )
    assert dec_err.allowed is False
