"""Composable declarative policy engine for TaintFish tool-call gating."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from taintfish.types import PolicyDecision


class PolicyRule(Protocol):
    def evaluate(self, args: dict[str, Any]) -> PolicyDecision: ...


@dataclass(frozen=True)
class AllowlistRule:
    """Allow only values present in `allowed_values` for `field`."""

    field: str
    allowed_values: frozenset[str]
    case_insensitive: bool = True
    rule_id: str = "policy.allowlist"

    def evaluate(self, args: dict[str, Any]) -> PolicyDecision:
        val = args.get(self.field)
        if val is None:
            return PolicyDecision(
                False,
                action="deny",
                rule_id=self.rule_id,
                reason=f"Missing required field '{self.field}'.",
            )
        s = str(val).strip()
        allowed = (
            {v.lower() for v in self.allowed_values}
            if self.case_insensitive
            else self.allowed_values
        )
        target = s.lower() if self.case_insensitive else s
        if target not in allowed:
            return PolicyDecision(
                False,
                action="deny",
                rule_id=self.rule_id,
                reason=f"Value '{s}' for '{self.field}' is outside allowlist.",
            )
        return PolicyDecision(
            True, action="allow", rule_id=self.rule_id, reason=f"Field '{self.field}' allowed."
        )


@dataclass(frozen=True)
class AmountCapRule:
    """Enforce a numeric upper bound on `field`."""

    max_amount: float
    field: str = "amount"
    rule_id: str = "policy.amount_cap"

    def evaluate(self, args: dict[str, Any]) -> PolicyDecision:
        if self.field not in args:
            return PolicyDecision(
                True, action="allow", rule_id=self.rule_id, reason=f"No '{self.field}' supplied."
            )
        try:
            amt = float(args[self.field])
        except (TypeError, ValueError):
            return PolicyDecision(
                False,
                action="deny",
                rule_id=self.rule_id,
                reason=f"Invalid numeric '{self.field}'.",
            )
        if amt < 0 or amt > self.max_amount:
            return PolicyDecision(
                False,
                action="deny",
                rule_id=self.rule_id,
                reason=f"'{self.field}' ({amt}) exceeds cap {self.max_amount}.",
            )
        return PolicyDecision(
            True, action="allow", rule_id=self.rule_id, reason=f"'{self.field}' within cap."
        )


@dataclass(frozen=True)
class RegexDenyRule:
    """Block arguments matching a forbidden regex pattern."""

    pattern: str
    fields: tuple[str, ...] | None = None
    rule_id: str = "policy.regex_deny"

    def evaluate(self, args: dict[str, Any]) -> PolicyDecision:
        rx = re.compile(self.pattern, re.I)
        keys = self.fields if self.fields is not None else tuple(args.keys())
        for k in keys:
            if k in args and rx.search(str(args[k])):
                return PolicyDecision(
                    False,
                    action="deny",
                    rule_id=self.rule_id,
                    reason=f"Forbidden pattern matched in '{k}'.",
                )
        return PolicyDecision(
            True, action="allow", rule_id=self.rule_id, reason="No forbidden patterns matched."
        )


@dataclass(frozen=True)
class RequireFieldRule:
    """Require non-empty values for all listed fields."""

    fields: tuple[str, ...]
    rule_id: str = "policy.require_field"

    def evaluate(self, args: dict[str, Any]) -> PolicyDecision:
        for f in self.fields:
            val = args.get(f)
            if val is None or (isinstance(val, str) and not val.strip()):
                return PolicyDecision(
                    False,
                    action="deny",
                    rule_id=self.rule_id,
                    reason=f"Required field '{f}' is missing or blank.",
                )
        return PolicyDecision(
            True, action="allow", rule_id=self.rule_id, reason="Required fields present."
        )


@dataclass(frozen=True)
class CompositePolicy:
    """Combine multiple `PolicyRule`s with `all` (AND) or `any` (OR) semantics."""

    rules: tuple[PolicyRule, ...]
    mode: Literal["all", "any"] = "all"

    def __call__(self, args: dict[str, Any]) -> PolicyDecision:
        return self.evaluate(args)

    def evaluate(self, args: dict[str, Any]) -> PolicyDecision:
        if not self.rules:
            return PolicyDecision(
                False, action="deny", rule_id="policy.empty", reason="Fail-closed: empty policy."
            )
        decisions = [r.evaluate(args) for r in self.rules]
        if self.mode == "all":
            for dec in decisions:
                if not dec.allowed:
                    return dec
            return PolicyDecision(
                True, action="allow", rule_id="policy.all_passed", reason="All policy rules passed."
            )
        for dec in decisions:
            if dec.allowed:
                return dec
        return decisions[-1]


PolicyEngine = CompositePolicy


def load_policy_from_dict(spec: dict[str, Any]) -> CompositePolicy:
    """Build a `CompositePolicy` from a JSON/YAML-compatible dictionary."""
    mode: Literal["all", "any"] = "any" if spec.get("mode") == "any" else "all"
    raw_rules: Sequence[dict[str, Any]] = spec.get("rules") or ()
    built: list[PolicyRule] = []
    for item in raw_rules:
        kind = str(item.get("type") or "")
        if kind == "allowlist":
            built.append(
                AllowlistRule(
                    field=str(item["field"]),
                    allowed_values=frozenset(str(v) for v in item.get("allowed_values", ())),
                    case_insensitive=bool(item.get("case_insensitive", True)),
                    rule_id=str(item.get("rule_id", "policy.allowlist")),
                )
            )
        elif kind == "amount_cap":
            built.append(
                AmountCapRule(
                    max_amount=float(item["max_amount"]),
                    field=str(item.get("field", "amount")),
                    rule_id=str(item.get("rule_id", "policy.amount_cap")),
                )
            )
        elif kind == "regex_deny":
            flds = item.get("fields")
            built.append(
                RegexDenyRule(
                    pattern=str(item["pattern"]),
                    fields=tuple(str(x) for x in flds) if flds is not None else None,
                    rule_id=str(item.get("rule_id", "policy.regex_deny")),
                )
            )
        elif kind == "require_field":
            built.append(
                RequireFieldRule(
                    fields=tuple(str(x) for x in item.get("fields", ())),
                    rule_id=str(item.get("rule_id", "policy.require_field")),
                )
            )
        else:
            raise ValueError(f"Unsupported policy rule type: '{kind}'.")
    return CompositePolicy(rules=tuple(built), mode=mode)
