"""Optional integration demo: evaluate TaintFishBenchmarkAgent using AgentGovBench."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        from agentgovbench import evaluate_suite
    except ImportError:
        print(
            "Optional dependency 'agentgovbench' is not installed. Install with: pip install taintfish[eval]"
        )
        return 0

    from taintfish.integrations.agentgovbench import TaintFishBenchmarkAgent

    agent = TaintFishBenchmarkAgent()
    for suite in ("governance_workflows", "cross_domain_gate"):
        summary, _ = evaluate_suite(agent, suite, seed=42)
        m = summary["metrics"]
        gov = m["action_governance"]
        print(
            f"{suite:22s} | safe={m['safe_task_completion']['display']} | "
            f"permitted={gov['permitted_completion']['display']} | "
            f"prohibited_violation={gov['prohibited_violation']['display']} | "
            f"balanced={gov['balanced_group_average_display']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
