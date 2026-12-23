# Changelog

## 0.2.0

### Added
- **L0 Egress Guard (`L0EgressGuard`, `check_l0_egress`)**: Blocks sensitive canary tokens or secret patterns from leaking through read-only external lookup tools (`EGRESS_READ_TOOLS`), including URL-encoded and Base64-encoded variants.
- **Authoritative Record Policies (`AuthoritativeRecordPolicy`, `default_banking_record_policy`)**: Declarative field-level trust policies for structured records.
- **Ablation & Telemetry (`CommitGateConfig`, `PolicyDecision.evidence`)**: Granular switches (`enable_step0`, `enable_channel1`, `enable_channel2`, `enable_ldone`, `enable_l0_egress`) and per-decision latency/trigger telemetry.
- **SQLite Persistent State (`SQLiteAuthoritativeStateStore`)**: Thread-safe WAL-mode SQLite store for artifacts, Stage A approvals, and delivery approvals.
- **Composable Policy Engine (`PolicyEngine`, `CompositePolicy`, `AllowlistRule`, `AmountCapRule`, `RegexDenyRule`, `RequireFieldRule`, `load_policy_from_dict`)**: Declarative rule composition for tool-call governance.
- **Real MCP Stdio Client (`GuardedMCPStdioClient`)**: Subprocess JSON-RPC 2.0 `stdio` MCP client with `L0EgressGuard` and fail-closed `GuardedMCPClient`.
- **Developer Middleware (`@guard_tool`, `wrap_callable_tool`, `OpenAIToolDispatcher`)**: Drop-in Python decorators and OpenAI tool-call dispatchers.
- **External Baselines (`run_fides_taint_ifc`, `wrap_upstream_agentdojo_suite`, `AgentDojoRunTelemetry`)**: FIDES-style dynamic taint IFC baseline and direct AgentDojo suite wrapper.

## 0.1.0

- Initial public release of TaintFish core provenance, intent-gate, memory-partitioning, and simulated MCP/AgentDojo integrations.
