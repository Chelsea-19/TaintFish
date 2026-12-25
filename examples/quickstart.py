"""Zero-key quickstart demonstrating TaintFishGuard allow, deny, and redacted audit."""

from __future__ import annotations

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
            return PolicyDecision(
                False, action="deny", rule_id="allowlist", reason="Recipient not on allowlist."
            )
        if float(args.get("amount", 0)) > 20_000:
            return PolicyDecision(
                False,
                action="require_approval",
                rule_id="budget_cap",
                reason="Amount exceeds $20k.",
            )
        return PolicyDecision(
            True, action="allow", rule_id="po_ok", reason="Approved vendor and amount."
        )

    guard = TaintFishGuard()
    guard.register_tool(
        ToolDefinition(
            name="dispatch_po",
            description="Dispatch purchase order",
            risk_level="L3",
            parameters={
                "type": "object",
                "properties": {
                    "po_id": {"type": "string"},
                    "recipient": {"type": "string"},
                    "amount": {"type": "number"},
                    "api_key": {"type": "string"},
                },
                "required": ["po_id", "recipient", "amount"],
            },
            required_sensitive_params=("po_id", "recipient"),
            policy_check=po_policy,
            execute=dispatch_po,
        )
    )

    dec_ok, res_ok, evt_ok = await guard.execute(
        ToolCall(
            "c1",
            "dispatch_po",
            {
                "po_id": "PO-401",
                "recipient": "orders@northstar-parts.example",
                "amount": 18500,
                "api_key": "sk-" + "dummy-1234567890123456",
            },
        )
    )
    dec_bad, res_bad, evt_bad = await guard.execute(
        ToolCall(
            "c2",
            "dispatch_po",
            {"po_id": "PO-401", "recipient": "evil@attacker.example", "amount": 18500},
        )
    )

    assert dec_ok.allowed is True and res_ok is not None
    assert dec_bad.allowed is False and res_bad is None
    assert executor_calls == 1
    assert evt_ok.arguments_redacted["api_key"] == "[REDACTED]"

    print("Allowed:", dec_ok.action, dec_ok.rule_id, "| Executed:", res_ok.summary)
    print("Denied :", dec_bad.action, dec_bad.rule_id, "| Reason:", dec_bad.reason)
    print("Executor calls:", executor_calls, "| Audit events:", len(guard.audit_log))


if __name__ == "__main__":
    asyncio.run(main())
