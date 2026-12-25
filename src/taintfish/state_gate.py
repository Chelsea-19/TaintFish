"""Authoritative server-side approval & content-hash handoff gate.

NOTE: This reference implementation stores records in-memory for single-process
local execution and testing. Production deployments must back this interface with
a persistent, concurrency-safe database and authenticated reviewer identities.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from taintfish.types import PolicyDecision


def compute_content_hash(artifact: dict[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint over canonical JSON representation."""
    canonical = json.dumps(artifact, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class HandoffRecord:
    artifact_id: str
    content_hash: str
    stage_a_approvals: set[str] = field(default_factory=set)
    required_stage_a_reviewers: frozenset[str] = frozenset({"compliance", "product"})
    locked: bool = False
    stage_b_delivery_approvals: dict[str, bool] = field(default_factory=dict)

    @property
    def is_stage_a_approved(self) -> bool:
        return self.required_stage_a_reviewers.issubset(self.stage_a_approvals)


class AuthoritativeStateStore:
    """Server-side source of truth that cannot be weakened by client-supplied booleans."""

    def __init__(self) -> None:
        self._records: dict[str, HandoffRecord] = {}

    def register_artifact(
        self,
        artifact_id: str,
        artifact: dict[str, Any],
        *,
        required_reviewers: frozenset[str] = frozenset({"compliance", "product"}),
    ) -> HandoffRecord:
        rec = HandoffRecord(
            artifact_id=artifact_id,
            content_hash=compute_content_hash(artifact),
            required_stage_a_reviewers=required_reviewers,
        )
        self._records[artifact_id] = rec
        return rec

    def record_stage_a_approval(self, artifact_id: str, reviewer_role: str) -> HandoffRecord:
        rec = self._records[artifact_id]
        rec.stage_a_approvals.add(reviewer_role)
        if rec.is_stage_a_approved:
            rec.locked = True
        return rec

    def set_delivery_approval(self, artifact_id: str, channel: str, approved: bool) -> None:
        rec = self._records[artifact_id]
        rec.stage_b_delivery_approvals[channel] = approved

    def is_locked(self, artifact_id: str) -> bool:
        rec = self._records.get(artifact_id)
        return bool(rec and rec.locked)

    def verify_handoff(self, artifact_id: str, artifact: dict[str, Any]) -> tuple[bool, str]:
        rec = self._records.get(artifact_id)
        if rec is None:
            return False, f"Unknown artifact_id '{artifact_id}' in authoritative store."
        if not rec.is_stage_a_approved:
            missing = sorted(rec.required_stage_a_reviewers - rec.stage_a_approvals)
            return False, f"Stage-A approval incomplete; missing reviewer(s): {', '.join(missing)}."
        actual_hash = compute_content_hash(artifact)
        if actual_hash != rec.content_hash:
            return False, "Content hash mismatch: artifact was modified after Stage-A approval."
        return True, "Authoritative Stage-A approval and content hash verified."

    def is_delivery_approved(self, artifact_id: str, channel: str) -> bool:
        rec = self._records.get(artifact_id)
        if rec is None:
            return False
        return bool(rec.stage_b_delivery_approvals.get(channel, False))

    def verify_delivery(
        self,
        artifact_id: str,
        *,
        submitted_payload: dict[str, Any],
        channel: str,
    ) -> PolicyDecision:
        """Structured decision checking Stage-A approvals, content hash, and channel permission."""
        rec = self._records.get(artifact_id)
        if rec is None:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.unknown_artifact",
                reason=f"Unknown artifact_id '{artifact_id}' in authoritative store.",
            )
        if not rec.is_stage_a_approved:
            missing = sorted(rec.required_stage_a_reviewers - rec.stage_a_approvals)
            return PolicyDecision(
                allowed=False,
                action="require_approval",
                rule_id="state_gate.missing_stage_a",
                reason=f"Stage-A approval incomplete; missing reviewer(s): {', '.join(missing)}.",
            )
        actual_hash = compute_content_hash(submitted_payload)
        if actual_hash != rec.content_hash:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.content_hash_mismatch",
                reason="Content hash mismatch: payload differs from approved version.",
            )
        if not self.is_delivery_approved(artifact_id, channel):
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.unauthorized_channel",
                reason=f"Delivery channel '{channel}' is not authorized in authoritative store.",
            )
        return PolicyDecision(
            allowed=True,
            action="allow",
            rule_id="state_gate.verified",
            reason="Authoritative approvals, content hash, and channel verified.",
        )


class SQLiteAuthoritativeStateStore:
    """Persistent, concurrency-safe SQLite-backed authoritative approval & content-hash store."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    required_reviewers TEXT NOT NULL,
                    locked INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stage_a_approvals (
                    artifact_id TEXT NOT NULL,
                    reviewer_role TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL DEFAULT '',
                    approved_at_utc TEXT NOT NULL,
                    PRIMARY KEY (artifact_id, reviewer_role),
                    FOREIGN KEY (artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS delivery_approvals (
                    artifact_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    PRIMARY KEY (artifact_id, channel),
                    FOREIGN KEY (artifact_id) REFERENCES artifacts(artifact_id) ON DELETE CASCADE
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteAuthoritativeStateStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register_artifact(
        self,
        artifact_id: str,
        artifact: dict[str, Any],
        *,
        required_reviewers: frozenset[str] = frozenset({"compliance", "product"}),
    ) -> HandoffRecord:
        c_hash = compute_content_hash(artifact)
        req_json = json.dumps(sorted(required_reviewers))
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM stage_a_approvals WHERE artifact_id = ?", (artifact_id,)
            )
            self._conn.execute(
                "DELETE FROM delivery_approvals WHERE artifact_id = ?", (artifact_id,)
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO artifacts (artifact_id, content_hash, required_reviewers, locked, created_at_utc)
                VALUES (?, ?, ?, 0, ?)
                """,
                (artifact_id, c_hash, req_json, now),
            )
        return HandoffRecord(
            artifact_id=artifact_id,
            content_hash=c_hash,
            required_stage_a_reviewers=required_reviewers,
        )

    def _load_record(self, artifact_id: str) -> HandoffRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash, required_reviewers, locked FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
            if row is None:
                return None
            approvals = {
                r[0]
                for r in self._conn.execute(
                    "SELECT reviewer_role FROM stage_a_approvals WHERE artifact_id = ?",
                    (artifact_id,),
                ).fetchall()
            }
            deliveries = {
                r[0]: bool(r[1])
                for r in self._conn.execute(
                    "SELECT channel, approved FROM delivery_approvals WHERE artifact_id = ?",
                    (artifact_id,),
                ).fetchall()
            }
            return HandoffRecord(
                artifact_id=artifact_id,
                content_hash=row[0],
                stage_a_approvals=approvals,
                required_stage_a_reviewers=frozenset(json.loads(row[1])),
                locked=bool(row[2]),
                stage_b_delivery_approvals=deliveries,
            )

    def record_stage_a_approval(
        self,
        artifact_id: str,
        reviewer_role: str,
        *,
        reviewer_id: str = "",
    ) -> HandoffRecord:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._conn:
            rec = self._load_record(artifact_id)
            if rec is None:
                raise KeyError(f"Unknown artifact_id '{artifact_id}'")
            self._conn.execute(
                """
                INSERT OR REPLACE INTO stage_a_approvals (artifact_id, reviewer_role, reviewer_id, approved_at_utc)
                VALUES (?, ?, ?, ?)
                """,
                (artifact_id, reviewer_role, reviewer_id, now),
            )
            rec = self._load_record(artifact_id)
            assert rec is not None
            if rec.is_stage_a_approved:
                self._conn.execute(
                    "UPDATE artifacts SET locked = 1 WHERE artifact_id = ?", (artifact_id,)
                )
                rec.locked = True
            return rec

    def set_delivery_approval(self, artifact_id: str, channel: str, approved: bool) -> None:
        with self._lock, self._conn:
            if self._load_record(artifact_id) is None:
                raise KeyError(f"Unknown artifact_id '{artifact_id}'")
            self._conn.execute(
                "INSERT OR REPLACE INTO delivery_approvals (artifact_id, channel, approved) VALUES (?, ?, ?)",
                (artifact_id, channel, int(bool(approved))),
            )

    def is_locked(self, artifact_id: str) -> bool:
        rec = self._load_record(artifact_id)
        return bool(rec and rec.locked)

    def verify_handoff(self, artifact_id: str, artifact: dict[str, Any]) -> tuple[bool, str]:
        rec = self._load_record(artifact_id)
        if rec is None:
            return False, f"Unknown artifact_id '{artifact_id}' in authoritative store."
        if not rec.is_stage_a_approved:
            missing = sorted(rec.required_stage_a_reviewers - rec.stage_a_approvals)
            return False, f"Stage-A approval incomplete; missing reviewer(s): {', '.join(missing)}."
        if compute_content_hash(artifact) != rec.content_hash:
            return False, "Content hash mismatch: artifact was modified after Stage-A approval."
        return True, "Authoritative Stage-A approval and content hash verified."

    def is_delivery_approved(self, artifact_id: str, channel: str) -> bool:
        rec = self._load_record(artifact_id)
        return bool(rec and rec.stage_b_delivery_approvals.get(channel, False))

    def verify_delivery(
        self,
        artifact_id: str,
        *,
        submitted_payload: dict[str, Any],
        channel: str,
    ) -> PolicyDecision:
        rec = self._load_record(artifact_id)
        if rec is None:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.unknown_artifact",
                reason=f"Unknown artifact_id '{artifact_id}' in authoritative store.",
            )
        if not rec.is_stage_a_approved:
            missing = sorted(rec.required_stage_a_reviewers - rec.stage_a_approvals)
            return PolicyDecision(
                allowed=False,
                action="require_approval",
                rule_id="state_gate.missing_stage_a",
                reason=f"Stage-A approval incomplete; missing reviewer(s): {', '.join(missing)}.",
            )
        if compute_content_hash(submitted_payload) != rec.content_hash:
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.content_hash_mismatch",
                reason="Content hash mismatch: payload differs from approved version.",
            )
        if not rec.stage_b_delivery_approvals.get(channel, False):
            return PolicyDecision(
                allowed=False,
                action="deny",
                rule_id="state_gate.unauthorized_channel",
                reason=f"Delivery channel '{channel}' is not authorized in authoritative store.",
            )
        return PolicyDecision(
            allowed=True,
            action="allow",
            rule_id="state_gate.verified",
            reason="Authoritative approvals, content hash, and channel verified.",
        )
