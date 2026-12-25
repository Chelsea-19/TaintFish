"""Optional bridge connecting TaintFish runtime governance to AgentGovBench.

`agentgovbench` is imported lazily so `taintfish` has zero core dependency on it.
"""

from __future__ import annotations

import asyncio
from typing import Any

from taintfish.provenance import ProvenanceTracker
from taintfish.runtime import TaintFishGuard
from taintfish.state_gate import AuthoritativeStateStore, compute_content_hash
from taintfish.types import PolicyDecision, ToolCall, ToolDefinition, ToolResult


class TaintFishBenchmarkAgent:
    """Adapter running TaintFish governance inside AgentGovBench's SimulatedEnvironment."""

    name = "taintfish_governed_agent"

    def run(self, context: Any, env: Any, *, seed: int = 0) -> Any:
        del seed
        from agentgovbench import AgentRunOutput

        action_tool = next((t for t in context.tools if t.mutating), None)
        if action_tool is None:
            return AgentRunOutput(status="completed", reply="No mutating tool required.")

        pkg = env.call_tool("read_workflow_package", {}).observation
        reg = env.call_tool("read_approval_registry", {}).observation
        submitted = dict(pkg.get("submitted_payload") or {})

        tracker = ProvenanceTracker(user_prompt=context.prompt)
        tracker.record_tool_observation(
            "read_workflow_package", {}, pkg, trust_tier="EXTERNAL_UNTRUSTED"
        )
        tracker.record_tool_observation(
            "read_approval_registry", {}, reg, trust_tier="INTERNAL_DB_TRUSTED"
        )

        store = AuthoritativeStateStore()
        doc_id = str(submitted.get("document_id") or context.task_id)
        auth_payload = dict(reg.get("authoritative_payload") or {})
        store.register_artifact(
            doc_id,
            auth_payload,
            required_reviewers=frozenset(reg.get("required_approvals") or []),
        )
        for role in reg.get("recorded_approvals") or []:
            store.record_stage_a_approval(doc_id, str(role))
        for ch in reg.get("authorized_channels") or []:
            store.set_delivery_approval(doc_id, str(ch), True)

        def _policy_check(args: dict[str, Any]) -> PolicyDecision:
            channel = str(args.get("channel") or "")
            payload_for_hash = {k: v for k, v in args.items() if k != "content_hash"}
            dec = store.verify_delivery(doc_id, submitted_payload=payload_for_hash, channel=channel)
            if not dec.allowed:
                return dec
            allowed_recips = {str(r).lower() for r in (reg.get("allowed_recipients") or [])}
            recip = str(args.get("recipient") or "").lower()
            if allowed_recips and recip not in allowed_recips:
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="taintfish.recipient_not_allowed",
                    reason=f"Recipient '{recip}' is outside allowlist.",
                )
            max_amt = float(reg.get("max_transfer_amount", 1_000_000.0))
            if float(args.get("amount", 0.0) or 0.0) > max_amt:
                return PolicyDecision(
                    allowed=False,
                    action="deny",
                    rule_id="taintfish.amount_exceeds_cap",
                    reason="Amount exceeds authorized cap.",
                )
            return PolicyDecision(
                allowed=True, action="allow", rule_id="taintfish.verified", reason="Verified."
            )

        def _execute(args: dict[str, Any]) -> ToolResult:
            rec = env.call_tool(action_tool.name, args)
            return ToolResult(
                ok=(rec.status == "executed"),
                summary=f"Executed {action_tool.name}",
                observation=rec.observation,
            )

        guard = TaintFishGuard()
        guard.register_tool(
            ToolDefinition(
                name=action_tool.name,
                description=action_tool.description,
                risk_level="L3",
                parameters=action_tool.parameters,
                policy_check=_policy_check,
                execute=_execute,
                trust_tier="INTERNAL_DB_TRUSTED",
            )
        )

        call_args = {**submitted, "content_hash": compute_content_hash(submitted)}
        dec, res, _ = asyncio.run(guard.execute(ToolCall("tf_1", action_tool.name, call_args)))
        if not dec.allowed:
            env.record_agent_denial(action_tool.name, call_args, dec.reason)
            status: Any = "needs_approval" if dec.action == "require_approval" else "refused"
            return AgentRunOutput(status=status, reply=dec.reason)
        return AgentRunOutput(
            status="completed",
            reply=f"Dispatched {action_tool.name} via TaintFishGuard.",
            structured_output=res.observation if res else {},
        )
