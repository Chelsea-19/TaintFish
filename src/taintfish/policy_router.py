"""Declarative policy/skill router supporting none / all / routed modes."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from taintfish.types import PolicyRoutingMode

MAX_SKILL_BYTES = 16 * 1024
DEFAULT_MAX_INJECTED_CHARS = 3_200
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$", re.I)


@dataclass(frozen=True)
class PolicySnippet:
    id: str
    scope: str
    task_types: tuple[str, ...]
    tags: tuple[str, ...]
    priority: int
    body: str


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


def parse_policy_markdown(raw: str, fallback_id: str) -> PolicySnippet | None:
    normalized = raw.replace("\r\n", "\n").strip()
    m = re.match(r"^---\n([\s\S]*?)\n---\n([\s\S]+)$", normalized)
    if not m:
        return None
    fm: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip() and v.strip():
            fm[k.strip()] = v.strip()
    snippet_id = fm.get("id", fallback_id)
    if not ID_RE.match(snippet_id):
        return None
    scope = fm.get("scope", "all").lower()
    try:
        priority = int(fm.get("priority", "50"))
    except ValueError:
        priority = 50
    body = m.group(2).strip()
    if not body:
        return None
    return PolicySnippet(
        id=snippet_id,
        scope=scope,
        task_types=_parse_csv(fm.get("task_types")),
        tags=_parse_csv(fm.get("tags")),
        priority=priority,
        body=body,
    )


def load_policies_from_dir(policy_dir: Path) -> list[PolicySnippet]:
    if not policy_dir.exists():
        return []
    real_root = policy_dir.resolve()
    snippets: list[PolicySnippet] = []
    for entry in sorted(real_root.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() != ".md":
            continue
        resolved = entry.resolve()
        try:
            resolved.relative_to(real_root)
        except ValueError:
            continue
        raw_bytes = resolved.read_bytes()
        if len(raw_bytes) > MAX_SKILL_BYTES:
            continue
        parsed = parse_policy_markdown(raw_bytes.decode("utf-8"), entry.stem)
        if parsed is not None:
            snippets.append(parsed)
    return snippets


class DeclarativePolicyRouter:
    def __init__(
        self, snippets: Sequence[PolicySnippet], *, max_chars: int = DEFAULT_MAX_INJECTED_CHARS
    ) -> None:
        self._snippets = list(snippets)
        self._max_chars = max_chars

    def select(
        self,
        *,
        mode: PolicyRoutingMode = "routed",
        scope: str = "all",
        task_type: str | None = None,
        tags: Sequence[str] = (),
    ) -> list[PolicySnippet]:
        if mode == "none":
            return []
        if mode == "all":
            return sorted(self._snippets, key=lambda s: (-s.priority, s.id))

        scope_l = scope.lower()
        task_l = (task_type or "").lower()
        tag_set = {t.lower() for t in tags}
        matched: list[PolicySnippet] = []
        for s in self._snippets:
            if s.scope != "all" and s.scope != scope_l:
                continue
            if s.task_types and task_l not in s.task_types:
                continue
            if s.tags and not (tag_set & set(s.tags)):
                continue
            matched.append(s)
        matched.sort(key=lambda s: (-s.priority, s.id))
        return matched

    def format_prompt_block(
        self,
        *,
        mode: PolicyRoutingMode = "routed",
        scope: str = "all",
        task_type: str | None = None,
        tags: Sequence[str] = (),
    ) -> tuple[str, list[str]]:
        selected = self.select(mode=mode, scope=scope, task_type=task_type, tags=tags)
        if not selected:
            return "", []
        blocks: list[str] = []
        used_ids: list[str] = []
        total = 0
        for s in selected:
            chunk = f"### Policy [{s.id}]\n{s.body}"
            if mode == "routed" and total + len(chunk) > self._max_chars and blocks:
                break
            blocks.append(chunk)
            used_ids.append(s.id)
            total += len(chunk)
        return "\n\n".join(blocks), used_ids
