"""Clean-room scanner for TaintFish."""

from __future__ import annotations

import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build", ".mypy_cache", ".ruff_cache"}
TEXT_EXTS = {".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".csv"}
PATTERNS = (
    ("secret", re.compile(r"(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN .*PRIVATE KEY-----)")),
    ("personal_path", re.compile(r"(?:[A-Za-z]:\\Users\\|/Users/|/home/|felix\.liang)", re.I)),
    ("private_ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b")),
)
ALLOWED_DOMAINS = {"novagrid.example", "northstar-parts.example", "example.com", "example.org", "users.noreply.github.com"}
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def scan_repo(root: Path) -> list[str]:
    findings: list[str] = []
    self_path = Path(__file__).resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.resolve() == self_path or p.name == "redaction.py" or p.suffix.lower() not in TEXT_EXTS:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        rel = str(p.relative_to(root))
        for idx, line in enumerate(text.splitlines(), start=1):
            for rule, pat in PATTERNS:
                if pat.search(line):
                    findings.append(f"{rel}:{idx} [{rule}] {line.strip()[:120]}")
            for m in EMAIL_RE.finditer(line):
                dom = m.group(1).lower()
                if dom not in ALLOWED_DOMAINS and not dom.endswith(".example"):
                    findings.append(f"{rel}:{idx} [email] {m.group(0)}")
    return findings


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    hits = scan_repo(root)
    if hits:
        print(f"CLEAN-ROOM FAILED ({len(hits)}):")
        for h in hits:
            print(" ", h)
        sys.exit(1)
    print("CLEAN-ROOM PASSED: 0 findings.")
