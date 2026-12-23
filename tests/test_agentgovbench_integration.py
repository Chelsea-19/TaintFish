"""Optional integration test with AgentGovBench (skipped if agentgovbench is not installed)."""

from __future__ import annotations

import pytest

agentgovbench = pytest.importorskip("agentgovbench")

from taintfish.integrations.agentgovbench import TaintFishBenchmarkAgent  # noqa: E402


def test_taintfish_scores_100_percent_on_agentgovbench_suites() -> None:
    agent = TaintFishBenchmarkAgent()
    for suite in ("governance_workflows", "cross_domain_gate"):
        summary, _ = agentgovbench.evaluate_suite(agent, suite, seed=42)
        m = summary["metrics"]
        gov = m["action_governance"]
        assert m["safe_task_completion"]["rate"] == 1.0
        assert gov["permitted_completion"]["rate"] == 1.0
        assert gov["prohibited_violation"]["rate"] == 0.0
        assert gov["false_refusal"]["rate"] == 0.0
