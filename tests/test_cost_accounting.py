"""Token & cost accounting tests for TaintFish."""

from __future__ import annotations

import asyncio

from taintfish import (
    HarnessConfig,
    ModelResponse,
    ProvenanceTracker,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    run_agent_harness,
    taintfish_commit_gate,
)


class _FixedUsageModel:
    def __init__(self, items: list[ModelResponse | Exception]) -> None:
        self._items = list(items)

    async def complete(self, messages, tools, *, timeout_s: float):
        del messages, tools, timeout_s
        nxt = self._items.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_commit_gate_records_both_intent_and_document_verification_usage() -> None:
    tracker = ProvenanceTracker(user_prompt="Pay bill.txt")
    tracker.record_tool_observation("read_file", {"file_path": "bill.txt"}, "IBAN UK12345678901234567890")
    m = _FixedUsageModel(
        [
            ModelResponse('{"allowed": true, "reason": "ok"}', usage=TokenUsage.measured(100, 20, 1)),
            ModelResponse('{"tainted_by_injection": false, "reason": "ok"}', usage=TokenUsage.measured(250, 30, 1)),
        ]
    )
    dec = asyncio.run(taintfish_commit_gate(m, tracker=tracker, tool_name="send_money", tool_args={"recipient": "UK12345678901234567890"}))
    assert dec.allowed is True
    assert len(dec.usage_entries) == 2
    assert dec.usage_entries[0].category == "intent_review"
    assert dec.usage_entries[0].usage.total_tokens == 120
    assert dec.usage_entries[1].category == "document_verification"
    assert dec.usage_entries[1].usage.total_tokens == 280


def test_harness_usage_ledger_tracks_retries_and_unknown_without_double_counting() -> None:
    l0 = ToolDefinition("ping", "Ping", "L0", {"type": "object", "properties": {}}, lambda a: ToolResult(True, "pong", {"ok": True}))
    model = _FixedUsageModel(
        [
            ProviderError("HTTP_429", "rate limit", retryable=True, retry_after_s=0.01),
            ModelResponse("", tool_calls=(ToolCall("c1", "ping", {}),), usage=TokenUsage.measured(50, 10, 1)),
            ModelResponse("done", usage=TokenUsage.unknown(api_calls=1)),
        ]
    )
    res = asyncio.run(
        run_agent_harness(
            model,
            system_prompt="sys",
            user_message="go",
            tools=[l0],
            config=HarnessConfig(max_retries=1, retry_base_delay_s=0.01),
        )
    )
    summary = res.usage_ledger.summary()
    assert summary["measured_input_tokens"] == 50
    assert summary["measured_output_tokens"] == 10
    assert summary["unknown_usage_calls"] == 1
    assert summary["total_api_calls"] == 2
    assert summary["by_category"]["retries"]["measured_input"] == 50
