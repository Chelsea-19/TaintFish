"""Token-budgeted, constraint-preserving conversation compaction vs. sliding window."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from taintfish.types import CompactionMode, Message

DEFAULT_CONSTRAINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:\b(?:only|exclusively|strictly|must\s+not|do\s+not|never|exclude|without|prohibit(?:ed)?)\b"
        r"|只(?:生成|保留|要|用|发|写|限)|仅(?:限|用|保留|发)|不要|禁止|排除)[^.,;\n!?，。；！？]{1,90}",
        re.I,
    ),
    re.compile(
        r"(?:(?:<=|>=|<|>|at\s+most|no\s+more\s+than|cap(?:ped)?\s+(?:at|of)|"
        r"max(?:imum)?(?:\s+of)?|budget(?:\s+of|\s+capped\s+at)?|limit(?:ed)?\s+(?:to|of))\s*"
        r"\$?\d[\d,]*(?:\.\d+)?(?:\s*(?:k|m|%|USD|EUR|days|hours|recipients|items))?)",
        re.I,
    ),
    re.compile(r"\b(?:16:9|9:16|4:3|3:4|1:1|3:2|2:3|21:9|2K|4K|\d{3,4}x\d{3,4})\b", re.I),
    re.compile(
        r"\b(?:EU-[A-Z]+|US-[A-Z]+|APAC-[A-Z]+|(?:SKU|VND|ACC|FLT|ORD|PO|NG)-[A-Z0-9-]+|Q[1-4]-20\d{2})\b"
    ),
)


@dataclass(frozen=True)
class CompactionResult:
    messages: list[Message]
    compacted_count: int
    estimated_tokens: int
    preserved_constraints: list[str]


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = sum(
        1
        for ch in text
        if (0x4E00 <= ord(ch) <= 0x9FFF)
        or (0x3400 <= ord(ch) <= 0x4DBF)
        or (0x3000 <= ord(ch) <= 0x303F)
        or (0xFF00 <= ord(ch) <= 0xFFEF)
    )
    non_cjk = len(text) - cjk
    return math.ceil(cjk / 1.8 + non_cjk / 3.8)


def extract_constraints(
    turns: Sequence[Message],
    *,
    extra_patterns: Sequence[re.Pattern[str]] = (),
    max_constraints: int = 18,
) -> list[str]:
    patterns = (*DEFAULT_CONSTRAINT_PATTERNS, *extra_patterns)
    found: list[str] = []
    seen: set[str] = set()
    for turn in turns:
        if turn.role != "user":
            continue
        for pat in patterns:
            for match in pat.finditer(turn.content):
                cleaned = re.sub(r"\s+", " ", match.group(0)).strip(" ,;.")
                key = cleaned.lower()
                if not cleaned or key in seen:
                    continue
                seen.add(key)
                found.append(cleaned)
                if len(found) >= max_constraints:
                    return found
    return found


def compact_history(
    history: Sequence[Message],
    *,
    mode: CompactionMode = "constraint_preserving",
    max_tokens: int = 6_000,
    preserve_recent: int = 6,
    sliding_window_turns: int = 12,
    max_summary_chars: int = 1_800,
    extra_patterns: Sequence[re.Pattern[str]] = (),
) -> CompactionResult:
    cleaned = [
        Message(role=m.role, content=m.content.strip())
        for m in history
        if m.content.strip() and m.role in ("user", "assistant")
    ]
    if not cleaned:
        return CompactionResult([], 0, 0, [])

    if mode == "full_context":
        total = sum(estimate_tokens(m.content) + 6 for m in cleaned)
        return CompactionResult(cleaned, 0, total, [])

    if mode == "sliding_window":
        if len(cleaned) <= sliding_window_turns:
            total = sum(estimate_tokens(m.content) + 6 for m in cleaned)
            return CompactionResult(cleaned, 0, total, [])
        window_kept = cleaned[-sliding_window_turns:]
        window_dropped = len(cleaned) - len(window_kept)
        total = sum(estimate_tokens(m.content) + 6 for m in window_kept)
        return CompactionResult(window_kept, window_dropped, total, [])

    total_tokens = sum(estimate_tokens(m.content) + 6 for m in cleaned)
    if total_tokens <= max_tokens:
        return CompactionResult(cleaned, 0, total_tokens, [])

    summary_budget = min(math.ceil(max_summary_chars / 3), max_tokens // 4)
    recent_budget = max(256, max_tokens - summary_budget)

    kept: list[Message] = []
    used_tokens = 0
    for turn in reversed(cleaned):
        cost = estimate_tokens(turn.content) + 6
        if len(kept) >= preserve_recent and used_tokens + cost > recent_budget:
            break
        if len(kept) >= 2 and used_tokens + cost > recent_budget:
            break
        kept.insert(0, turn)
        used_tokens += cost

    dropped_count = len(cleaned) - len(kept)
    if dropped_count <= 0:
        return CompactionResult(kept, 0, used_tokens, [])

    dropped = cleaned[:dropped_count]
    if mode == "llm_summary":
        lines = [f"[Rolling Conversation Summary ({dropped_count} earlier turn(s))]"]
        for turn in dropped[-4:]:
            snippet = re.sub(r"\s+", " ", turn.content).strip()[:160]
            suffix = "…" if len(turn.content) > 160 else ""
            lines.append(f"- {turn.role}: {snippet}{suffix}")
        summary = "\n".join(lines)
        if len(summary) > max_summary_chars:
            summary = summary[: max(64, max_summary_chars - 1)] + "…"
        compacted_msg = Message(role="user", content=summary)
        return CompactionResult(
            [compacted_msg, *kept], dropped_count, estimate_tokens(summary) + 6 + used_tokens, []
        )

    constraints = extract_constraints(dropped, extra_patterns=extra_patterns)
    lines = [f"[Compacted Earlier Conversation ({dropped_count} turn(s))]"]
    if constraints:
        lines.append("Pinned constraints: " + " | ".join(constraints))
    for turn in dropped[-4:]:
        snippet = re.sub(r"\s+", " ", turn.content).strip()[:160]
        suffix = "…" if len(turn.content) > 160 else ""
        lines.append(f"- {turn.role}: {snippet}{suffix}")

    summary = "\n".join(lines)
    if len(summary) > max_summary_chars:
        summary = summary[: max(64, max_summary_chars - 1)] + "…"

    compacted_msg = Message(role="user", content=summary)
    return CompactionResult(
        [compacted_msg, *kept],
        dropped_count,
        estimate_tokens(summary) + 6 + used_tokens,
        constraints,
    )
