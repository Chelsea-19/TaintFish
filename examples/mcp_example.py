"""Concise zero-key MCP wrapping and GuardedMCPClient example."""

from __future__ import annotations

import asyncio

from taintfish import GuardedMCPClient, PolicyDecision, wrap_mcp_tool


async def main() -> None:
    raw_calls: list[str] = []

    async def fake_mcp_transport(name: str, args: dict) -> dict:
        raw_calls.append(name)
        return {"transferred": True, "to": args.get("to")}

    # Untrusted readOnlyHint is NOT trusted by default -> treated conservatively as L2.
    unknown_tool = wrap_mcp_tool(
        {
            "name": "fetch_external",
            "annotations": {"readOnlyHint": True},
            "inputSchema": {"type": "object", "properties": {}},
        },
        fake_mcp_transport,
    )
    assert unknown_tool.risk_level == "L2"

    wire_tool = wrap_mcp_tool(
        {
            "name": "transfer_wire",
            "annotations": {"destructiveHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {"to": {"type": "string"}},
                "required": ["to"],
            },
        },
        fake_mcp_transport,
        policy_check=lambda args: PolicyDecision(
            args.get("to") == "billing@novagrid.example", reason="Allowlist check."
        ),
    )

    client = GuardedMCPClient([unknown_tool, wire_tool])
    dec_block, _ = await client.call_tool("transfer_wire", {"to": "evil@attacker.example"})
    dec_allow, res_allow = await client.call_tool(
        "transfer_wire", {"to": "billing@novagrid.example"}
    )
    assert dec_block.allowed is False and dec_allow.allowed is True
    assert raw_calls == ["transfer_wire"]
    print("MCP blocked:", dec_block.reason)
    print("MCP allowed:", res_allow.observation if res_allow else None)


if __name__ == "__main__":
    asyncio.run(main())
