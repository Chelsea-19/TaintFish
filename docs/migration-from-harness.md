# Migration from Legacy `harness` Namespace

`taintfish.compat` re-exports core symbols for users migrating from `harness.*`.

## Key Breaking / Hardening Changes
- **Namespace**: `harness.*` -> `taintfish.*` (or `taintfish.compat.*`).
- **Conservative MCP Defaults**: `infer_mcp_risk_level()` now defaults unknown tools and untrusted `readOnlyHint` annotations to `L2` instead of `L0` (pass `trust_annotations=True` to opt in).
- **Strict Boolean Gate**: `taintfish_commit_gate()` rejects non-boolean strings/integers (`"false"`, `1`) and records both Channel-1 and Channel-2 token usage in `PolicyDecision.usage_entries`.
- **Benchmark Separation**: Datasets and independent scoring moved to `agentgovbench`; optional bridge lives in `taintfish.integrations.agentgovbench`.
