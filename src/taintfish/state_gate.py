"""Authoritative server-side approval & content-hash handoff gate.

NOTE: This reference implementation stores records in-memory for single-process
local execution and testing. Production deployments must back this interface with
a persistent, concurrency-safe database and authenticated reviewer identities.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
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
