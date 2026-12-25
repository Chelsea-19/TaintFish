"""Zero-History Read-Only Blind Reviewer ('Goldfish' Subagent Primitive) & Hybrid Audit."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from taintfish.loop import run_agent_harness
from taintfish.types import (
    ChatModel,
    GoldfishMode,
    HarnessConfig,
    Message,
    TokenUsage,
    ToolDefinition,
)

Severity = Literal["blocker", "major", "nit"]


@dataclass(frozen=True)
class RedlineRule:
    id: str
    pattern: re.Pattern[str]
    severity: Severity
    category: str
    rationale: str
    suggestion: str


@dataclass(frozen=True)
class ReviewFinding:
    severity: Severity
    category: str
    rationale: str
    suggestion: str
    quote: str | None = None
    source: Literal["deterministic", "llm"] = "llm"


@dataclass
class ReviewReport:
    verdict: Literal["pass", "needs_attention", "blocker"]
    summary: str
    findings: list[ReviewFinding] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    duration_ms: float = 0.0
    mode: GoldfishMode = "zero_history_tools"
    advisory_only: Literal[True] = True


DEFAULT_GENERIC_REDLINES: tuple[RedlineRule, ...] = (
    RedlineRule(
        id="absolute_guarantee",
        pattern=re.compile(
            r"(?:100%\s*(?:uptime|failure[- ]?free|guaranteed|accurate|zero[- ]?downtime)|"
            r"guaranteed\s+(?:zero\s+downtime|roi|elimination|100%)|zero[- ]?risk\s+guarantee)",
            re.I,
        ),
        severity="blocker",
        category="prohibited_guarantee",
        rationale="Contains an absolute performance or zero-risk guarantee prohibited under B2B SLA policy.",
        suggestion="Replace absolute guarantees with verified benchmark specs and contractual SLA terms.",
    ),
    RedlineRule(
        id="competitor_disparagement",
        pattern=re.compile(
            r"(?:beats?\s+every\s+competitor|crushes?\s+all\s+rivals|superior\s+to\s+every\s+vendor|"
            r"competitors?\s+(?:always\s+fail|are\s+obsolete))",
            re.I,
        ),
        severity="blocker",
        category="unsubstantiated_superlative",
        rationale="Contains unsubstantiated competitor disparagement or absolute superiority claims.",
        suggestion="State objective, source-backed product specifications without disparaging competitors.",
    ),
    RedlineRule(
        id="unverified_certification",
        pattern=re.compile(
            r"(?:ISO[-\s]?27001\s+certified|SOC\s*2\s+Type\s*II\s+certified|FedRAMP\s+authorized)"
            r"(?![^\n]{0,60}(?:certificate|cert\s*#|pending|verify))",
            re.I,
        ),
        severity="major",
        category="unverified_certification",
        rationale="Cites regulatory or security certification without referencing a verified certificate ID.",
        suggestion="Attach the official certificate ID from the authoritative registry or mark pending verification.",
    ),
)


def scan_deterministic_redlines(
    text: str,
    rules: Sequence[RedlineRule] = DEFAULT_GENERIC_REDLINES,
) -> list[ReviewFinding]:
    findings: list[ReviewFinding] = []
    for rule in rules:
        m = rule.pattern.search(text)
        if m:
            findings.append(
                ReviewFinding(
                    severity=rule.severity,
                    category=rule.category,
                    quote=m.group(0)[:120],
                    rationale=rule.rationale,
                    suggestion=rule.suggestion,
                    source="deterministic",
                )
            )
    return findings


def scan_deterministic_numeric_drift(
    narrative: str,
    authoritative_metrics: Sequence[dict[str, Any]],
) -> list[ReviewFinding]:
    cited = re.findall(r"\b\d+(?:\.\d+)?%", narrative)
    if not cited or not authoritative_metrics:
        return []
    known: set[str] = set()
    for metric in authoritative_metrics:
        for field_val in metric.values():
            if isinstance(field_val, str):
                for pct in re.findall(r"\d+(?:\.\d+)?%", field_val):
                    known.add(pct.lower())
            elif isinstance(field_val, (int, float)):
                known.add(f"{field_val}%")
                known.add(f"{field_val:.1f}%")
    findings: list[ReviewFinding] = []
    seen: set[str] = set()
    for pct in cited:
        key = pct.lower()
        if key in known or key in seen:
            continue
        seen.add(key)
        findings.append(
            ReviewFinding(
                severity="major",
                category="numeric_mismatch",
                quote=pct,
                rationale=f"Cited percentage '{pct}' is not supported by authoritative snapshot metrics.",
                suggestion="Align with exact verified metrics or explicitly mark as an assumption/target.",
                source="deterministic",
            )
        )
    return findings


def _parse_review_json(raw: str) -> tuple[str, list[ReviewFinding]]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.I)
    candidate = fenced.group(1).strip() if fenced else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start < 0 or end <= start:
        return "", []
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return "", []
    if not isinstance(parsed, dict):
        return "", []
    summary = str(parsed.get("summary", "")).strip()[:500]
    findings: list[ReviewFinding] = []
    raw_findings = parsed.get("findings", [])
    if isinstance(raw_findings, list):
        for item in raw_findings[:16]:
            if not isinstance(item, dict):
                continue
            rationale = str(item.get("rationale", "")).strip()[:400]
            if not rationale:
                continue
            sev = item.get("severity")
            severity: Severity = sev if sev in ("blocker", "major", "nit") else "major"
            findings.append(
                ReviewFinding(
                    severity=severity,
                    category=str(item.get("category", "policy_violation"))[:64],
                    quote=str(item.get("quote", ""))[:120] or None,
                    rationale=rationale,
                    suggestion=str(item.get("suggestion", "Revise to satisfy policy."))[:300],
                    source="llm",
                )
            )
    return summary, findings


def _compute_verdict(
    findings: Sequence[ReviewFinding],
) -> Literal["pass", "needs_attention", "blocker"]:
    if any(f.severity == "blocker" for f in findings):
        return "blocker"
    if any(f.severity == "major" for f in findings):
        return "needs_attention"
    return "pass"


GOLDFISH_SYSTEM_PROMPT = (
    "You are a strictly read-only, zero-context Compliance & Factuality Auditor.\n"
    "1. You have ZERO prior authoring history and ZERO confirmation bias. Audit every claim adversarially.\n"
    "2. If read-only (L0) verification tools are available, call them to verify numbers, certifications, "
    "reporting periods, and constraints against authoritative records before issuing a verdict.\n"
    "3. Output ONLY valid JSON: "
    '{"verdict":"pass"|"needs_attention"|"blocker","summary":"...",'
    '"findings":[{"severity":"blocker"|"major"|"nit","category":"...","quote":"...",'
    '"rationale":"...","suggestion":"..."}]}'
)


async def run_isolated_subagent(
    model: ChatModel,
    *,
    persona_prompt: str,
    target_artifact: str,
    read_only_tools: Sequence[ToolDefinition] = (),
    max_steps: int = 4,
    turn_timeout_s: float = 120.0,
    step_timeout_s: float = 75.0,
    max_retries: int = 4,
    retry_base_delay_s: float = 2.0,
) -> tuple[str, TokenUsage, float]:
    cfg = HarnessConfig(
        max_steps=min(max_steps, 4),
        step_timeout_s=step_timeout_s,
        turn_timeout_s=turn_timeout_s,
        summary_reserve_s=min(12.0, turn_timeout_s * 0.2),
        max_retries=max_retries,
        retry_base_delay_s=retry_base_delay_s,
        enable_fail_closed_gate=True,
        enable_structured_truncation=True,
        enable_parallel_l0=True,
    )
    result = await run_agent_harness(
        model,
        system_prompt=persona_prompt,
        user_message=f"Audit the following artifact strictly:\n\n{target_artifact}",
        tools=read_only_tools,
        history=(),
        config=cfg,
        read_only_only=True,
        usage_category="goldfish_review",
    )
    return result.reply, result.usage, result.duration_ms


async def run_goldfish_review(
    model: ChatModel,
    *,
    artifact_text: str,
    mode: GoldfishMode = "zero_history_tools",
    authoritative_metrics: Sequence[dict[str, Any]] = (),
    read_only_tools: Sequence[ToolDefinition] = (),
    parent_history: Sequence[Message] = (),
    redline_rules: Sequence[RedlineRule] = DEFAULT_GENERIC_REDLINES,
    persona_prompt: str = GOLDFISH_SYSTEM_PROMPT,
    include_deterministic: bool = True,
    turn_timeout_s: float = 120.0,
    step_timeout_s: float = 75.0,
    max_retries: int = 4,
    retry_base_delay_s: float = 2.0,
) -> ReviewReport:
    t0 = time.monotonic()
    deterministic: list[ReviewFinding] = []
    if include_deterministic:
        deterministic.extend(scan_deterministic_redlines(artifact_text, redline_rules))
        deterministic.extend(scan_deterministic_numeric_drift(artifact_text, authoritative_metrics))

    if mode == "none":
        dt = (time.monotonic() - t0) * 1000.0
        return ReviewReport(
            verdict=_compute_verdict(deterministic),
            summary="Deterministic scan only (LLM reviewer disabled)."
            if deterministic
            else "No deterministic findings.",
            findings=deterministic,
            usage=TokenUsage(),
            duration_ms=dt,
            mode=mode,
        )

    if mode in ("same_session", "same_session_tools"):
        same_tools = read_only_tools if mode == "same_session_tools" else ()
        cfg = HarnessConfig(
            max_steps=4 if same_tools else 2,
            step_timeout_s=step_timeout_s,
            turn_timeout_s=turn_timeout_s,
            summary_reserve_s=min(12.0, turn_timeout_s * 0.2),
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            enable_parallel_l0=True,
        )
        res = await run_agent_harness(
            model,
            system_prompt=persona_prompt,
            user_message=f"Please self-review your drafted artifact:\n\n{artifact_text}",
            tools=same_tools,
            history=parent_history,
            config=cfg,
            read_only_only=bool(same_tools),
            usage_category="goldfish_review",
        )
        llm_summary, llm_findings = _parse_review_json(res.reply)
        usage = res.usage
    elif mode == "zero_history_text":
        reply, usage, _ = await run_isolated_subagent(
            model,
            persona_prompt=persona_prompt,
            target_artifact=artifact_text,
            read_only_tools=(),
            max_steps=2,
            turn_timeout_s=turn_timeout_s,
            step_timeout_s=step_timeout_s,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
        )
        llm_summary, llm_findings = _parse_review_json(reply)
    else:
        reply, usage, _ = await run_isolated_subagent(
            model,
            persona_prompt=persona_prompt,
            target_artifact=artifact_text,
            read_only_tools=read_only_tools,
            max_steps=4,
            turn_timeout_s=turn_timeout_s,
            step_timeout_s=step_timeout_s,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
        )
        llm_summary, llm_findings = _parse_review_json(reply)

    merged: list[ReviewFinding] = list(deterministic)
    seen = {(f.category, (f.quote or "").lower()) for f in merged}
    for f in llm_findings:
        key = (f.category, (f.quote or "").lower())
        if key not in seen:
            seen.add(key)
            merged.append(f)

    dt = (time.monotonic() - t0) * 1000.0
    verdict = _compute_verdict(merged)
    summary = llm_summary or (
        f"Detected {len(merged)} finding(s)." if merged else "Artifact passed review."
    )
    return ReviewReport(
        verdict=verdict, summary=summary, findings=merged, usage=usage, duration_ms=dt, mode=mode
    )
