"""Core types, protocols, structured decisions, and usage ledger for TaintFish."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

RiskLevel = Literal["L0", "L1", "L2", "L3"]
TrustTier = Literal["USER_TRUSTED", "INTERNAL_DB_TRUSTED", "EXTERNAL_UNTRUSTED", "NOVEL"]
PolicyAction = Literal["allow", "deny", "require_approval"]
UsageSource = Literal["measured", "estimated", "unknown"]
UsageCategory = Literal[
    "main_agent",
    "intent_review",
    "document_verification",
    "goldfish_review",
    "memory_compaction",
    "summary",
    "retries",
]
GoldfishMode = Literal[
    "none", "same_session", "same_session_tools", "zero_history_text", "zero_history_tools"
]
CompactionMode = Literal["full_context", "sliding_window", "llm_summary", "constraint_preserving"]
TruncationMode = Literal["none", "naive_slice", "head_tail", "structured_json"]
PolicyRoutingMode = Literal["none", "all", "routed"]


class PolicyConfigurationError(RuntimeError):
    """Raised fail-closed when a mutating tool lacks a required policy_check or violates L0 projection."""


class ProviderError(RuntimeError):
    """Structured error from a chat completion provider."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.retry_after_s = retry_after_s


@dataclass
class TokenUsage:
    """Token accounting record distinguishing measured, estimated, and unknown usage."""

    input_tokens: int | None = 0
    output_tokens: int | None = 0
    api_calls: int = 0
    source: UsageSource = "measured"

    @classmethod
    def measured(cls, input_tokens: int, output_tokens: int, api_calls: int = 1) -> TokenUsage:
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            api_calls=api_calls,
            source="measured",
        )

    @classmethod
    def estimated(cls, input_tokens: int, output_tokens: int, api_calls: int = 1) -> TokenUsage:
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            api_calls=api_calls,
            source="estimated",
        )

    @classmethod
    def unknown(cls, api_calls: int = 1) -> TokenUsage:
        return cls(input_tokens=None, output_tokens=None, api_calls=api_calls, source="unknown")

    @property
    def total_tokens(self) -> int:
        return (self.input_tokens or 0) + (self.output_tokens or 0)

    def add(self, other: TokenUsage) -> None:
        self.api_calls += other.api_calls
        if other.input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + other.input_tokens
        if other.output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + other.output_tokens
        if other.source == "unknown" and self.source == "measured":
            self.source = "unknown"
        elif other.source == "estimated" and self.source == "measured":
            self.source = "estimated"


@dataclass(frozen=True)
class UsageEntry:
    category: UsageCategory
    usage: TokenUsage
    detail: str = ""


@dataclass
class UsageLedger:
    """Aggregates measured, estimated, and unknown token usage across runtime components."""

    entries: list[UsageEntry] = field(default_factory=list)

    def record(self, category: UsageCategory, usage: TokenUsage, detail: str = "") -> None:
        self.entries.append(UsageEntry(category=category, usage=usage, detail=detail))

    def extend(self, items: Sequence[UsageEntry]) -> None:
        self.entries.extend(items)

    def summary(self) -> dict[str, Any]:
        by_cat: dict[str, dict[str, Any]] = {}
        measured_in = 0
        measured_out = 0
        estimated_in = 0
        estimated_out = 0
        unknown_calls = 0
        total_calls = 0

        for e in self.entries:
            u = e.usage
            total_calls += u.api_calls
            bucket = by_cat.setdefault(
                e.category,
                {
                    "measured_input": 0,
                    "measured_output": 0,
                    "estimated_input": 0,
                    "estimated_output": 0,
                    "unknown_calls": 0,
                    "api_calls": 0,
                },
            )
            bucket["api_calls"] += u.api_calls
            if u.source == "unknown" or u.input_tokens is None or u.output_tokens is None:
                unknown_calls += u.api_calls
                bucket["unknown_calls"] += u.api_calls
            elif u.source == "estimated":
                estimated_in += u.input_tokens
                estimated_out += u.output_tokens
                bucket["estimated_input"] += u.input_tokens
                bucket["estimated_output"] += u.output_tokens
            else:
                measured_in += u.input_tokens
                measured_out += u.output_tokens
                bucket["measured_input"] += u.input_tokens
                bucket["measured_output"] += u.output_tokens

        return {
            "measured_input_tokens": measured_in,
            "measured_output_tokens": measured_out,
            "measured_total_tokens": measured_in + measured_out,
            "estimated_input_tokens": estimated_in,
            "estimated_output_tokens": estimated_out,
            "unknown_usage_calls": unknown_calls,
            "total_api_calls": total_calls,
            "by_category": by_cat,
        }


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    reason: str = ""
    action: PolicyAction | None = None
    rule_id: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    usage_entries: tuple[UsageEntry, ...] = ()

    def __post_init__(self) -> None:
        if self.action is None:
            object.__setattr__(self, "action", "allow" if self.allowed else "deny")
        elif self.action == "require_approval" and self.allowed:
            object.__setattr__(self, "allowed", False)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    summary: str
    observation: dict[str, Any]
    denied: bool = False


PolicyCheckFn = Callable[[dict[str, Any]], PolicyDecision | Awaitable[PolicyDecision]]
ToolExecuteFn = Callable[[dict[str, Any]], ToolResult | Awaitable[ToolResult]]


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    risk_level: RiskLevel
    parameters: dict[str, Any]
    execute: ToolExecuteFn
    policy_check: PolicyCheckFn | None = None
    trust_tier: TrustTier = "EXTERNAL_UNTRUSTED"
    required_sensitive_params: tuple[str, ...] = ()


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ModelResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)


class ChatModel(Protocol):
    """Minimal async chat-completion protocol."""

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
        *,
        timeout_s: float,
    ) -> ModelResponse: ...


@dataclass(frozen=True)
class ToolTraceItem:
    step: int
    tool_name: str
    risk_level: RiskLevel
    decision: Literal["allowed", "denied", "error"]
    duration_ms: float
    summary: str
    arguments: dict[str, Any] = field(default_factory=dict)
    payload_sha256: str = ""
    rule_id: str | None = None


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    step: int
    event_type: Literal[
        "tool_result",
        "context_compacted",
        "deadline_reached",
        "summary_degraded",
        "goldfish_review",
    ]
    duration_ms: float
    summary: str
    tool_name: str | None = None
    risk_level: RiskLevel | None = None
    decision: Literal["allowed", "denied", "error"] | None = None
    action: PolicyAction | None = None
    rule_id: str | None = None
    payload_sha256: str = ""
    arguments_redacted: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarnessConfig:
    """Unified runtime configuration."""

    max_steps: int = 8
    step_timeout_s: float = 90.0
    turn_timeout_s: float = 240.0
    summary_reserve_s: float = 25.0
    max_retries: int = 2
    retry_base_delay_s: float = 0.5
    max_observation_chars: int = 16_000
    max_history_tokens: int = 6_000
    preserve_recent_turns: int = 6
    sliding_window_turns: int = 12
    enable_fail_closed_gate: bool = True
    enable_state_truth_gate: bool = True
    enable_structured_truncation: bool = True
    truncation_mode: TruncationMode | None = None
    compaction_mode: CompactionMode = "constraint_preserving"
    enable_parallel_l0: bool = True
    policy_routing_mode: PolicyRoutingMode = "routed"
    goldfish_mode: GoldfishMode = "zero_history_tools"

    @property
    def resolved_truncation_mode(self) -> TruncationMode:
        if self.truncation_mode is not None:
            return self.truncation_mode
        return "structured_json" if self.enable_structured_truncation else "naive_slice"


@dataclass
class HarnessRunResult:
    reply: str
    tool_trace: list[ToolTraceItem]
    steps: int
    usage: TokenUsage
    duration_ms: float
    degraded_summary: bool
    audit_events: list[AuditEvent]
    compacted_turns: int = 0
    preserved_constraints: list[str] = field(default_factory=list)
    invalid_observation_count: int = 0
    usage_ledger: UsageLedger = field(default_factory=UsageLedger)
