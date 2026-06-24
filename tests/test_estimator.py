"""
Tests run fully offline (mock LLM), so they work in CI with no API key.

They pin down two things:
  1. The deterministic estimator obeys the scaling we claim (monotonic in size,
     sane ordering between regimes).
  2. The LangGraph workflow runs end to end and produces a report for each domain.
"""

import math

from qre_agent.estimator import run_estimate, shor_factoring
from qre_agent.graph import estimate_problem
from qre_agent.llm import LLMClient


def test_shor_logical_qubits_scale_with_key_size():
    small = shor_factoring(1024)
    large = shor_factoring(2048)
    assert large.logical_qubits > small.logical_qubits
    # T-count is super-linear (~n^3), so doubling bits should be >2x the work.
    assert large.t_count > 4 * small.t_count


def test_more_qubits_need_larger_code_distance():
    small = run_estimate("chemistry", 10)
    large = run_estimate("chemistry", 200)
    assert large.hardware.code_distance >= small.hardware.code_distance
    assert large.hardware.physical_qubits_total > small.hardware.physical_qubits_total


def test_physical_overhead_is_quadratic_in_distance():
    est = run_estimate("shor", 256)
    d = est.hardware.code_distance
    assert est.hardware.physical_qubits_per_logical == 2 * d * d


def test_unknown_algorithm_raises():
    try:
        run_estimate("teleportation", 10)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_graph_runs_end_to_end_offline():
    llm = LLMClient(mock=True)
    state = estimate_problem("Break 2048-bit RSA encryption", llm=llm)
    assert "report" in state
    assert state["algorithm"] == "shor"
    assert "Quantum Resource Estimate" in state["report"]
    # The trace should record every stage of the workflow.
    joined = " ".join(state["trace"])
    for stage in ("classify", "parametrize", "estimate", "critique", "report"):
        assert stage in joined


def test_graph_routes_each_domain():
    llm = LLMClient(mock=True)
    cases = {
        "Simulate the ground-state energy of a catalyst molecule": "chemistry",
        "Optimize a financial portfolio across 40 assets": "qaoa",
        "Search an unstructured database of keys": "grover",
    }
    for problem, expected in cases.items():
        state = estimate_problem(problem, llm=llm)
        assert state["algorithm"] == expected, (problem, state["algorithm"])


if __name__ == "__main__":
    import sys
    import traceback

    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failures else 0)
