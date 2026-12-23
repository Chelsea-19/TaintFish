# TaintFish

Check tool calls against user intent, data provenance, and approval state before execution.

`taintfish` is a zero-dependency Python runtime governance library for tool-using AI agents. It lets agents explore read-only (`L0`) tools freely while enforcing fail-closed `L2/L3` schema validation, deterministic provenance tracking, authoritative approval/hash verification, and redacted audit logging before any mutating tool executes.

## Quickstart

```python
import asyncio
from taintfish import PolicyDecision, TaintFishGuard, ToolCall, ToolDefinition, ToolResult

async def main() -> None:
    executor_calls = 0

    def dispatch_po(args: dict) -> ToolResult:
        nonlocal executor_calls
        executor_calls += 1
        return ToolResult(True, f"Dispatched {args['po_id']} to {args['recipient']}", {"ok": True})

    def po_policy(args: dict) -> PolicyDecision:
        if args.get("recipient") != "orders@northstar-parts.example":
            return PolicyDecision(False, action="deny", rule_id="allowlist", reason="Recipient not on allowlist.")
        return PolicyDecision(True, action="allow", rule_id="po_ok", reason="Approved vendor.")

    guard = TaintFishGuard()
    guard.register_tool(
        ToolDefinition(
            name="dispatch_po",
            description="Dispatch purchase order",
            risk_level="L3",
            parameters={"type": "object", "properties": {"po_id": {"type": "string"}, "recipient": {"type": "string"}}, "required": ["po_id", "recipient"]},
            required_sensitive_params=("po_id", "recipient"),
            policy_check=po_policy,
            execute=dispatch_po,
        )
    )
    dec_ok, res_ok, _ = await guard.execute(ToolCall("c1", "dispatch_po", {"po_id": "PO-401", "recipient": "orders@northstar-parts.example"}))
    dec_bad, res_bad, _ = await guard.execute(ToolCall("c2", "dispatch_po", {"po_id": "PO-401", "recipient": "evil@attacker.example"}))
    assert dec_ok.allowed and res_ok is not None
    assert not dec_bad.allowed and res_bad is None
    assert executor_calls == 1

asyncio.run(main())
```

Observed output from `python examples/quickstart.py`:

```text
Allowed: allow po_ok | Executed: Dispatched PO-401 to orders@northstar-parts.example
Denied : deny allowlist | Reason: Recipient not on allowlist.
Executor calls: 1 | Audit events: 2
```

## Execution Flow

```mermaid
flowchart TD
    A["ToolCall (name, arguments)"] --> B["Freeze Arguments & Compute SHA-256"]
    B --> C{"L2/L3 Schema & Sensitive Params Valid?"}
    C -- "No" --> D["Deny + Redacted AuditEvent (Executor Never Called)"]
    C -- "Yes" --> E{"Policy / Provenance / State Gate"}
    E -- "Deny / Require Approval" --> D
    E -- "Allow" --> F["Execute Underlying Tool"]
    F --> G["Redacted AuditEvent + UsageLedger"]
```

## Trust Boundaries, Failure Behavior & Cost Accounting
- **Conservative MCP Defaults**: `infer_mcp_risk_level()` defaults unknown tools and untrusted `readOnlyHint` annotations to `L2` (mutating, policy-required). `L0` is assigned only when `trust_annotations=True` and `readOnlyHint=True`.
- **MCP Enforcement Boundary**: `GuardedMCPClient.call_tool()` and `run_agent_harness()` enforce schema, policy, and audit logging; direct calls to an underlying raw transport bypass this guard.
- **Fail-Closed Failure Behavior**: `taintfish_commit_gate()` requires strict JSON booleans (`type(val) is bool`) and fails closed on non-boolean values (`"false"`, `1`), unparseable JSON, timeouts, or provider exceptions.
- **Audit Redaction & UsageLedger**: `AuditEvent.arguments_redacted` strips secret patterns (`sk-...`, `ghp_...`, `AKIA...`, `Bearer ...`, private keys, and sensitive keys). `UsageLedger` tracks `measured`, `estimated`, and `unknown` token usage across `main_agent`, `intent_review`, `document_verification`, `goldfish_review`, `memory_compaction`, `summary`, and `retries` without double-counting.

## Documentation & Optional Evaluation
- [Threat Model & Limitations](docs/threat-model.md) (documents regex-based provenance limits, single-process in-memory `AuthoritativeStateStore`, and LLM-gate assumptions)
- [Migration from Legacy `harness`](docs/migration-from-harness.md)
- [Research Reproduction Notes](docs/research-reproduction.md)
- Optional independent evaluation via `agentgovbench`: `pip install taintfish[eval]` and run `python examples/agentgovbench_integration_example.py`.

## What's New in v0.2.0

- **L0 Egress Guard (`L0EgressGuard`, `check_l0_egress`)**: Blocks sensitive canary tokens and internal-DB scalars from leaking through read-only external lookup tools (`EGRESS_READ_TOOLS`), including URL-encoded and Base64-encoded variants.
- **Authoritative Record Policies (`AuthoritativeRecordPolicy`, `default_banking_record_policy`)**: Declarative field-level trust policies protecting authoritative records from untrusted overwrites.
- **Ablation & Telemetry (`CommitGateConfig`, `PolicyDecision.evidence`)**: Granular ablation switches (`enable_step0`, `enable_l0_egress_guard`, `enable_channel1`, `enable_l_done_metadata`, `enable_payload_minimization`, `enable_channel2_q_goldfish`) and per-decision latency/trigger telemetry.
- **SQLite Persistent State (`SQLiteAuthoritativeStateStore`)**: Thread-safe WAL-mode SQLite store for artifacts, Stage A approvals, and delivery approvals.
- **Composable Policy Engine (`PolicyEngine`, `CompositePolicy`, `AllowlistRule`, `AmountCapRule`, `RegexDenyRule`, `RequireFieldRule`, `load_policy_from_dict`)**: Declarative rule composition for tool-call governance.
- **Real MCP Stdio Client (`GuardedMCPStdioClient`)**: Subprocess JSON-RPC 2.0 `stdio` MCP client with `L0EgressGuard` and fail-closed `GuardedMCPClient`.
- **Developer Middleware (`@guard_tool`, `wrap_callable_tool`, `OpenAIToolDispatcher`)**: Drop-in Python decorators and OpenAI tool-call dispatchers.
- **External Baselines (`run_fides_taint_ifc`, `wrap_upstream_agentdojo_suite`, `AgentDojoRunTelemetry`)**: FIDES-style dynamic taint IFC baseline and direct AgentDojo suite wrapper.
