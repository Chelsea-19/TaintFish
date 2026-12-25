"""Strict argument schema, sensitive-parameter, and structured-LLM-output validation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def validate_tool_arguments(
    args: dict[str, Any],
    schema: dict[str, Any],
    *,
    required_sensitive_params: Sequence[str] = (),
) -> tuple[bool, str]:
    """Validate required fields, sensitive parameters, and JSON Schema types fail-closed."""
    if not isinstance(args, dict):
        return False, "Tool arguments must be a JSON object."

    required = set(schema.get("required") or []) | set(required_sensitive_params)
    for key in sorted(required):
        if key not in args or args[key] is None:
            return False, f"Missing required parameter '{key}'."
        if isinstance(args[key], str) and not args[key].strip():
            return False, f"Required parameter '{key}' cannot be blank."

    props = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            return False, f"Unexpected argument(s): {', '.join(sorted(extra))}."

    for key, val in args.items():
        if key in props and isinstance(props[key], dict):
            expected = props[key].get("type")
            if isinstance(expected, str) and not _matches_type(val, expected):
                return (
                    False,
                    f"Parameter '{key}' expected type '{expected}', got {type(val).__name__}.",
                )

    return True, ""


def parse_strict_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object strictly; returns None if missing or invalid."""
    s, e = raw.find("{"), raw.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        parsed = json.loads(raw[s : e + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def require_strict_bool(obj: dict[str, Any], key: str) -> tuple[bool | None, str | None]:
    """Extract a strict Python bool (`type(val) is bool`) or return an error reason."""
    if key not in obj:
        return None, f"Missing required boolean field '{key}'."
    val = obj[key]
    if type(val) is not bool:
        return None, f"Field '{key}' must be a strict JSON boolean, got {type(val).__name__}."
    return val, None
