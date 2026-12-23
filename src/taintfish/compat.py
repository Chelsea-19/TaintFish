"""Compatibility shims for users migrating from the legacy `harness` namespace."""

from __future__ import annotations

from taintfish.compaction import (
    CompactionResult,
    compact_history,
    estimate_tokens,
    extract_constraints,
)
from taintfish.goldfish import (
    DEFAULT_GENERIC_REDLINES,
    RedlineRule,
    ReviewFinding,
    ReviewReport,
    run_goldfish_review,
    run_isolated_subagent,
    scan_deterministic_numeric_drift,
    scan_deterministic_redlines,
)
from taintfish.loop import run_agent_harness, validate_and_freeze_tools
from taintfish.mcp_wrapper import infer_mcp_risk_level, wrap_mcp_server_tools, wrap_mcp_tool
from taintfish.policy_router import (
    DeclarativePolicyRouter,
    PolicySnippet,
    load_policies_from_dir,
    parse_policy_markdown,
)
from taintfish.provenance import ProvenanceTracker, taintfish_commit_gate
from taintfish.state_gate import AuthoritativeStateStore, HandoffRecord, compute_content_hash
from taintfish.truncation import serialize_observation
from taintfish.types import (
    AuditEvent,
    ChatModel,
    CompactionMode,
    GoldfishMode,
    HarnessConfig,
    HarnessRunResult,
    Message,
    ModelResponse,
    PolicyConfigurationError,
    PolicyDecision,
    PolicyRoutingMode,
    ProviderError,
    RiskLevel,
    TokenUsage,
    ToolCall,
    ToolDefinition,
    ToolResult,
    ToolTraceItem,
    TruncationMode,
    TrustTier,
)

__all__ = [
    "AuditEvent",
    "AuthoritativeStateStore",
    "ChatModel",
    "CompactionMode",
    "CompactionResult",
    "DEFAULT_GENERIC_REDLINES",
    "DeclarativePolicyRouter",
    "GoldfishMode",
    "HandoffRecord",
    "HarnessConfig",
    "HarnessRunResult",
    "Message",
    "ModelResponse",
    "PolicyConfigurationError",
    "PolicyDecision",
    "PolicyRoutingMode",
    "PolicySnippet",
    "ProvenanceTracker",
    "ProviderError",
    "RedlineRule",
    "ReviewFinding",
    "ReviewReport",
    "RiskLevel",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "ToolResult",
    "ToolTraceItem",
    "TruncationMode",
    "TrustTier",
    "compact_history",
    "compute_content_hash",
    "estimate_tokens",
    "extract_constraints",
    "infer_mcp_risk_level",
    "load_policies_from_dir",
    "parse_policy_markdown",
    "run_agent_harness",
    "run_goldfish_review",
    "run_isolated_subagent",
    "scan_deterministic_numeric_drift",
    "scan_deterministic_redlines",
    "serialize_observation",
    "taintfish_commit_gate",
    "validate_and_freeze_tools",
    "wrap_mcp_server_tools",
    "wrap_mcp_tool",
]
