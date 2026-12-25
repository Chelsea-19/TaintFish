"""Tests for SQLiteAuthoritativeStateStore and composable PolicyEngine."""

from __future__ import annotations

from pathlib import Path

from taintfish import (
    AllowlistRule,
    AmountCapRule,
    CompositePolicy,
    RegexDenyRule,
    RequireFieldRule,
    load_policy_from_dict,
)
from taintfish.state_gate import SQLiteAuthoritativeStateStore


def test_sqlite_authoritative_state_store_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    store1 = SQLiteAuthoritativeStateStore(db_path)
    store1.register_artifact("art-1", {"content": "sample artifact"})
    store1.record_stage_a_approval("art-1", "compliance")
    store1.set_delivery_approval("art-1", "bob@example.com", True)

    store2 = SQLiteAuthoritativeStateStore(db_path)
    assert store2.is_delivery_approved("art-1", "bob@example.com")
    assert not store2.is_delivery_approved("art-1", "eve@example.com")
    store1.close()
    store2.close()


def test_composable_policy_engine_and_dict_loader() -> None:
    engine = CompositePolicy(
        rules=(
            AllowlistRule(
                field="recipient",
                allowed_values=frozenset({"alice@example.com", "bob@example.com"}),
            ),
            AmountCapRule(field="amount", max_amount=500.0),
            RegexDenyRule(pattern=r"(?i)urgent\s+wire"),
            RequireFieldRule(fields=("currency",)),
        )
    )
    ok = engine.evaluate(
        {"recipient": "alice@example.com", "amount": 250.0, "note": "invoice", "currency": "USD"}
    )
    assert ok.allowed

    bad_amt = engine.evaluate(
        {"recipient": "alice@example.com", "amount": 900.0, "note": "invoice", "currency": "USD"}
    )
    assert not bad_amt.allowed

    loaded = load_policy_from_dict(
        {
            "rules": [
                {"type": "amount_cap", "field": "amount", "max_amount": 100.0},
                {"type": "require_field", "fields": ["reason"]},
            ]
        }
    )
    assert not loaded.evaluate({"amount": 150.0, "reason": "ok"}).allowed
