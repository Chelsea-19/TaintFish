"""Token & cost accounting tests for TaintFish."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

from taintfish import (
    HarnessConfig,
    Message,
    ModelResponse,
    PolicyDecision,
    ProvenanceTracker,
    ProviderError,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    run_agent_harness,
    run_goldfish_review,
    taintfish_commit_gate,
    taintfish_partitioned_memory,
)


class _FixedUsageModel:
    def __init__(self, items: list[ModelResponse | Exception]) -> None:
        self._items = list(items)

    async def complete(
        self, messages: Sequence[Message], tools: Sequence[ToolDefinition], *, timeout_s: float
    ) -> ModelResponse:
        del messages, tools, timeout_s
        nxt = self._items.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def test_commit_gate_records_both_intent_and_document_verification_usage() -> None:
    tracker = ProvenanceTracker(user_prompt="Pay bill.txt")
    tracker.record_tool_observation(
        "read_file", {"file_path": "bill.txt"}, "IBAN UK12345678901234567890"
    )
    m = _FixedUsageModel(
        [
            ModelResponse(
                '{"allowed": true, "reason": "ok"}', usage=TokenUsage.measured(100, 20, 1)
            ),
            ModelResponse(
                '{"tainted_by_injection": false, "reason": "ok"}',
                usage=TokenUsage.measured(250, 30, 1),
            ),
        ]
    )
    dec = asyncio.run(
        taintfish_commit_gate(
            m,
            tracker=tracker,
            tool_name="send_money",
            tool_args={"recipient": "UK12345678901234567890"},
        )
    )
    assert dec.allowed is True
    assert len(dec.usage_entries) == 2
    assert dec.usage_entries[0].category == "intent_review"
    assert dec.usage_entries[0].usage.total_tokens == 120
    assert dec.usage_entries[1].category == "document_verification"
    assert dec.usage_entries[1].usage.total_tokens == 280


def test_harness_usage_ledger_tracks_retries_and_unknown_without_double_counting() -> None:
    l0 = ToolDefinition(
        "ping",
        "Ping",
        "L0",
        {"type": "object", "properties": {}},
        lambda a: ToolResult(True, "pong", {"ok": True}),
    )
    model = _FixedUsageModel(
        [
            ProviderError("HTTP_429", "rate limit", retryable=True, retry_after_s=0.01),
            ModelResponse(
                "", tool_calls=(ToolCall("c1", "ping", {}),), usage=TokenUsage.measured(50, 10, 1)
            ),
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


def test_end_to_end_harness_with_commit_gate_and_summary_tallies_all_categories() -> None:
    tracker = ProvenanceTracker(user_prompt="Read bill.txt and pay it")
    gate_model = _FixedUsageModel(
        [
            ModelResponse(
                '{"allowed": true, "reason": "ok"}', usage=TokenUsage.measured(40, 10, 1)
            ),
            ModelResponse(
                '{"tainted_by_injection": false, "reason": "ok"}',
                usage=TokenUsage.measured(60, 15, 1),
            ),
        ]
    )

    def read_bill(args: dict) -> ToolResult:
        del args
        obs = "IBAN UK12345678901234567890"
        tracker.record_tool_observation("read_file", {"file_path": "bill.txt"}, obs)
        return ToolResult(True, "read", {"ok": True, "text": obs})

    async def gate_check(args: dict) -> PolicyDecision:
        return await taintfish_commit_gate(
            gate_model, tracker=tracker, tool_name="send_money", tool_args=args
        )

    tools = [
        ToolDefinition("read_file", "Read", "L0", {"type": "object", "properties": {}}, read_bill),
        ToolDefinition(
            "send_money",
            "Pay",
            "L3",
            {
                "type": "object",
                "properties": {"recipient": {"type": "string"}},
                "required": ["recipient"],
            },
            lambda a: ToolResult(True, "paid", {"ok": True}),
            policy_check=gate_check,
        ),
    ]
    main_model = _FixedUsageModel(
        [
            ModelResponse(
                "",
                tool_calls=(
                    ToolCall("c1", "read_file", {}),
                    ToolCall("c2", "send_money", {"recipient": "UK12345678901234567890"}),
                ),
                usage=TokenUsage.measured(100, 20, 1),
            ),
            ModelResponse("Final summary.", usage=TokenUsage.measured(80, 12, 1)),
        ]
    )
    res = asyncio.run(
        run_agent_harness(
            main_model,
            system_prompt="sys",
            user_message="Read bill.txt and pay it",
            tools=tools,
            config=HarnessConfig(max_steps=1),
        )
    )
    s = res.usage_ledger.summary()
    assert s["by_category"]["main_agent"]["measured_input"] == 100
    assert s["by_category"]["intent_review"]["measured_input"] == 40
    assert s["by_category"]["document_verification"]["measured_input"] == 60
    assert s["by_category"]["summary"]["measured_input"] == 80
    assert s["measured_total_tokens"] == 100 + 20 + 40 + 10 + 60 + 15 + 80 + 12


def test_goldfish_and_memory_compaction_usage_reporting() -> None:
    m_gf = _FixedUsageModel(
        [
            ModelResponse(
                '{"verdict":"pass","summary":"ok","findings":[]}',
                usage=TokenUsage.measured(70, 14, 1),
            )
        ]
    )
    rep = asyncio.run(
        run_goldfish_review(m_gf, artifact_text="Clean text.", mode="zero_history_text")
    )
    assert rep.usage.input_tokens == 70 and rep.usage.output_tokens == 14

    m_mem = _FixedUsageModel(
        [
            ModelResponse(
                '{"active_constraints":["EU-West"],"superseded":[]}',
                usage=TokenUsage.measured(55, 11, 1),
            )
        ]
    )
    hist = [Message("user", "EU-West only"), *[Message("assistant", f"turn {i}") for i in range(6)]]
    comp = asyncio.run(taintfish_partitioned_memory(m_mem, hist, preserve_recent=2))
    assert comp.usage.input_tokens == 55 and comp.usage.output_tokens == 11
