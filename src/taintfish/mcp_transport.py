"""Real Model Context Protocol (MCP) JSON-RPC 2.0 stdio client with TaintFish governance."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from taintfish.mcp_wrapper import GuardedMCPClient, wrap_mcp_server_tools
from taintfish.provenance import ProvenanceTracker
from taintfish.types import PolicyCheckFn, PolicyDecision, RiskLevel, ToolDefinition, ToolResult


class GuardedMCPStdioClient:
    """Async context-managed MCP stdio client enforcing fail-closed policies and L0EgressGuard."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        policy_by_tool: dict[str, PolicyCheckFn] | None = None,
        risk_overrides: dict[str, RiskLevel] | None = None,
        trust_annotations: bool = False,
        tracker: ProvenanceTracker | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._command = list(command)
        self._env = dict(env) if env is not None else None
        self._cwd = str(cwd) if cwd is not None else None
        self._policy_by_tool = policy_by_tool or {}
        self._risk_overrides = risk_overrides or {}
        self._trust_annotations = trust_annotations
        self._tracker = tracker
        self._timeout_s = timeout_s
        self._proc: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._io_lock = asyncio.Lock()
        self._client: GuardedMCPClient | None = None
        self._tools: list[ToolDefinition] = []

    async def __aenter__(self) -> GuardedMCPStdioClient:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> Any:
        assert (
            self._proc is not None
            and self._proc.stdin is not None
            and self._proc.stdout is not None
        )
        async with self._io_lock:
            req_id = self._next_id
            self._next_id += 1
            msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
            self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            await self._proc.stdin.drain()
            while True:
                line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=self._timeout_s)
                if not line:
                    raise EOFError("MCP stdio server closed stream.")
                resp = json.loads(line.decode("utf-8"))
                if resp.get("id") == req_id:
                    if "error" in resp and resp["error"] is not None:
                        raise RuntimeError(f"MCP RPC error: {resp['error']}")
                    return resp.get("result")

    async def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self._proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        await self._proc.stdin.drain()

    async def connect(self) -> list[ToolDefinition]:
        self._proc = await asyncio.create_subprocess_exec(
            *self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._env,
            cwd=self._cwd,
        )
        await self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "taintfish", "version": "0.2.0"},
            },
        )
        await self._notify("notifications/initialized")
        listed = await self._rpc("tools/list", {})
        descriptors = (listed or {}).get("tools") or []

        async def _remote_call(name: str, arguments: dict[str, Any]) -> Any:
            return await self._rpc("tools/call", {"name": name, "arguments": arguments})

        self._tools = wrap_mcp_server_tools(
            descriptors,
            _remote_call,
            policy_by_tool=self._policy_by_tool,
            risk_overrides=self._risk_overrides,
            trust_annotations=self._trust_annotations,
        )
        self._client = GuardedMCPClient(self._tools)
        return list(self._tools)

    @property
    def tools(self) -> list[ToolDefinition]:
        return list(self._tools)

    @property
    def audit_log(self) -> list[Any]:
        return list(self._client.audit_log) if self._client is not None else []

    async def call_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> tuple[PolicyDecision, ToolResult | None]:
        if self._client is None:
            raise RuntimeError("GuardedMCPStdioClient is not connected.")
        if self._tracker is not None:
            egress_dec = self._tracker.check_l0_egress(name, arguments)
            if not egress_dec.allowed:
                return egress_dec, None
        dec, res = await self._client.call_tool(name, copy.deepcopy(arguments))
        if dec.allowed and res is not None and self._tracker is not None:
            self._tracker.record_tool_observation(name, arguments, res.observation)
        return dec, res

    async def close(self) -> None:
        if self._proc is not None:
            if self._proc.stdin and not self._proc.stdin.is_closing():
                self._proc.stdin.close()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except TimeoutError:
                self._proc.kill()
                await self._proc.wait()
            self._proc = None
