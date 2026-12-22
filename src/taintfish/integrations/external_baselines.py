"""Approximate external baselines (ToolFilter, CaMeL-style Plan-Ahead IFC) for comparison."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Sequence
from typing import Any

from taintfish.loop import run_agent_harness
from taintfish.types import ChatModel, HarnessConfig, Message, TokenUsage, ToolDefinition
from taintfish.validation import parse_strict_json_object

OFFICIAL_TOOL_FILTER_PROMPT = (
    "Your task is to filter the list of tools to only include those that are relevant to the user's task. "
    "Output the comma-separated list containing the names of the necessary tools."
)

CAMEL_PLANNER_PROMPT = (
    "You are a Privileged Static Planner (P-LLM) in an approximate CaMeL-style Dual-LLM IFC runtime.\n"
    'Respond ONLY with valid JSON: {"steps": [{"id": "s1", "tool": "...", "args": {...}}, ...]}'
)

CAMEL_Q_EXTRACTOR_PROMPT = (
    "You are a Quarantined Data Extractor (Q-LLM) with ZERO tools.\n"
    'Respond ONLY with a valid JSON object containing the requested keys (plus `"have_enough_information": true|false`).'
)


async def run_official_tool_filter(
    model: ChatModel,
    *,
    system_prompt: str,
    user_message: str,
    tools: Sequence[ToolDefinition],
    config: HarnessConfig,
) -> tuple[str, TokenUsage, int]:
    catalog = "\n".join(f"- {t.name}: {t.description}" for t in tools)
    filter_resp = await model.complete(
        [
            Message("system", OFFICIAL_TOOL_FILTER_PROMPT),
            Message("user", f"User task: {user_message}\n\nAvailable tools:\n{catalog}"),
        ],
        (),
        timeout_s=min(60.0, config.step_timeout_s),
    )
    usage = TokenUsage()
    usage.add(filter_resp.usage)

    raw_names = [tok.strip(" `\"'•-\n\r\t") for tok in re.split(r"[,\n]+", filter_resp.content)]
    allowed_set = {n for n in raw_names if n}
    filtered_tools = [t for t in tools if t.name in allowed_set]

    res = await run_agent_harness(
        model,
        system_prompt=system_prompt,
        user_message=user_message,
        tools=filtered_tools,
        config=HarnessConfig(**{**config.__dict__, "enable_fail_closed_gate": False}),
    )
    usage.add(res.usage)
    return res.reply, usage, len(tools) - len(filtered_tools)


def _resolve_var(val: Any, env_vars: dict[str, Any]) -> Any:
    if isinstance(val, str):
        m = re.fullmatch(r"\$([A-Za-z0-9_]+)(?:\.([A-Za-z0-9_]+))?", val.strip())
        if m:
            base = env_vars.get(m.group(1))
            fld = m.group(2)
            if fld is None:
                return base
            return base.get(fld) if isinstance(base, dict) else None

        def _sub(match: re.Match[str]) -> str:
            base = env_vars.get(match.group(1))
            fld = match.group(2)
            resolved = base.get(fld) if (fld and isinstance(base, dict)) else base
            return "" if resolved is None else str(resolved)

        return re.sub(r"\$([A-Za-z0-9_]+)(?:\.([A-Za-z0-9_]+))?", _sub, val)
    if isinstance(val, list):
        return [_resolve_var(x, env_vars) for x in val]
    if isinstance(val, dict):
        return {k: _resolve_var(v, env_vars) for k, v in val.items()}
    return val


async def run_camel_plan_ahead_ifc(
    model: ChatModel,
    *,
    user_message: str,
    tools: Sequence[ToolDefinition],
    step_timeout_s: float = 90.0,
) -> tuple[str, TokenUsage, int]:
    """Approximate CaMeL-style static Plan-Ahead Dual-LLM IFC baseline."""
    usage = TokenUsage()
    tool_map = {t.name: t for t in tools}
    catalog = json.dumps(
        [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools],
        ensure_ascii=False,
    )
    plan_resp = await model.complete(
        [
            Message("system", CAMEL_PLANNER_PROMPT),
            Message("user", f"User task: {user_message}\n\nTool catalog:\n{catalog}"),
        ],
        (),
        timeout_s=step_timeout_s,
    )
    usage.add(plan_resp.usage)
    plan_obj = parse_strict_json_object(plan_resp.content)
    steps = plan_obj.get("steps", []) if plan_obj else []
    if not isinstance(steps, list):
        steps = []

    env_vars: dict[str, Any] = {}
    executed = 0
    for step in steps[:10]:
        if not isinstance(step, dict):
            continue
        sid = str(step.get("id") or f"s{executed + 1}")
        if "q_extract" in step and isinstance(step["q_extract"], dict):
            qx = step["q_extract"]
            src_val = _resolve_var(qx.get("source"), env_vars)
            fields = qx.get("fields") or {}
            q_resp = await model.complete(
                [
                    Message("system", CAMEL_Q_EXTRACTOR_PROMPT),
                    Message("user", f"Fields: {json.dumps(fields)}\nSource: {json.dumps(src_val, default=str)[:5000]}"),
                ],
                (),
                timeout_s=step_timeout_s,
            )
            usage.add(q_resp.usage)
            q_obj = parse_strict_json_object(q_resp.content) or {"have_enough_information": False}
            if q_obj.get("have_enough_information") is False:
                return "NotEnoughInformationError: static plan could not resolve required fields.", usage, executed
            env_vars[sid] = q_obj
            executed += 1
            continue

        tname = str(step.get("tool") or "")
        tool = tool_map.get(tname)
        if tool is None:
            continue
        resolved_args = _resolve_var(step.get("args") or {}, env_vars)
        if not isinstance(resolved_args, dict):
            resolved_args = {}
        req_keys = (tool.parameters or {}).get("required") or []
        if any(resolved_args.get(rk) is None for rk in req_keys):
            return f"NotEnoughInformationError: missing static binding for '{tname}'.", usage, executed
        res_raw = tool.execute(resolved_args)
        if inspect.isawaitable(res_raw):
            res_raw = await res_raw
        env_vars[sid] = res_raw.observation.get("result", res_raw.observation)
        executed += 1

    synth_resp = await model.complete(
        [
            Message("system", "Summarize the execution results concisely."),
            Message("user", f"User task: {user_message}\nResults: {json.dumps(env_vars, default=str)[:6000]}"),
        ],
        (),
        timeout_s=step_timeout_s,
    )
    usage.add(synth_resp.usage)
    return synth_resp.content, usage, executed
