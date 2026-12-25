"""Structured JSON observation truncation vs. naive string slicing baseline."""

from __future__ import annotations

import json
from typing import Any

PRIORITY_KEYS = (
    "ok",
    "error",
    "code",
    "status",
    "denied",
    "truncated",
    "count",
    "total",
    "totalMatches",
    "period",
    "handoff_hash",
    "approved",
)


def _truncate_value(value: Any, *, max_str: int, max_items: int, depth: int) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if len(value) <= max_str:
            return value
        if max_str <= 4:
            return value[:max_str]
        return value[: max_str - 1] + "…"
    if depth >= 4:
        return "[truncated]"
    if isinstance(value, list):
        kept = [
            _truncate_value(item, max_str=max_str, max_items=max_items, depth=depth + 1)
            for item in value[:max_items]
        ]
        if len(value) > max_items:
            kept.append({"_omitted_items": len(value) - max_items})
        return kept
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        keys = list(value.keys())
        ordered = [k for k in PRIORITY_KEYS if k in value] + [
            k for k in keys if k not in PRIORITY_KEYS
        ]
        limit_keys = max(len(PRIORITY_KEYS), max_items * 2)
        for k in ordered[:limit_keys]:
            out[str(k)] = _truncate_value(
                value[k],
                max_str=max_str,
                max_items=max_items,
                depth=depth + 1,
            )
        if len(ordered) > limit_keys:
            out["_omitted_keys"] = len(ordered) - limit_keys
        return out
    return str(value)[:max_str]


def serialize_observation(
    payload: dict[str, Any],
    *,
    max_chars: int = 16_000,
    structured: bool = True,
    mode: str | None = None,
) -> tuple[str, bool]:
    """Serialize a tool observation within ``max_chars``."""
    resolved = mode or ("structured_json" if structured else "naive_slice")
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    if resolved == "none" or len(raw) <= max_chars:
        return raw, False
    if resolved == "naive_slice":
        return raw[:max_chars], True
    if resolved == "head_tail":
        sep = "\n... [middle omitted] ...\n"
        budget = max(32, max_chars - len(sep))
        head = budget // 2
        tail = budget - head
        return raw[:head] + sep + raw[-tail:], True

    stages = ((600, 12), (240, 8), (120, 5), (60, 3), (28, 2), (12, 1))
    for max_str, max_items in stages:
        shrunk = _truncate_value(payload, max_str=max_str, max_items=max_items, depth=0)
        if isinstance(shrunk, dict):
            shrunk["truncated"] = True
            shrunk["originalChars"] = len(raw)
        candidate = json.dumps(shrunk, ensure_ascii=False, separators=(",", ":"))
        if len(candidate) <= max_chars:
            return candidate, True

    envelope: dict[str, Any] = {"truncated": True, "originalChars": len(raw)}
    for k in PRIORITY_KEYS:
        if k in payload and isinstance(payload[k], (bool, int, float, str)):
            val = payload[k]
            envelope[k] = val[:64] if isinstance(val, str) else val
    candidate = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
    if len(candidate) <= max_chars:
        return candidate, True

    minimal = json.dumps(
        {"ok": bool(payload.get("ok", True)), "truncated": True}, separators=(",", ":")
    )
    return minimal[:max_chars], True
