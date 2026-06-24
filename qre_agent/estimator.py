"""
Deterministic fault-tolerant resource estimation.

These are the "tools" the LLM agent calls. They contain no LLM calls and no
randomness -- given the same parameters they always return the same estimate,
so they are unit-testable and auditable.

The formulas are first-order, textbook-level approximations drawn from the
surface-code / fault-tolerant literature (e.g. Fowler et al. 2012 on surface
codes; Gidney & Ekera 2019 on factoring). They are meant to put estimates in
the right *order of magnitude* and to make the cost drivers explicit -- they are
NOT a substitute for a tool like Microsoft's Azure Quantum Resource Estimator or
a hand analysis by a quantum algorithms researcher. That limitation is stated
plainly so the numbers are never oversold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Optional


# ---------------------------------------------------------------------------
# Algorithm-level logical resource models
# ---------------------------------------------------------------------------
# Each model maps a problem size to *logical* resources: how many logical qubits
# the algorithm needs and how many expensive non-Clifford (T / Toffoli) gates it
# consumes. In a fault-tolerant machine the T-count, not the qubit count, usually
# dominates the runtime, which is why we track it separately.

@dataclass
class LogicalResources:
    logical_qubits: int
    t_count: float          # number of T gates (Toffoli ~= 4 T gates)
    algorithm: str
    rationale: str


def shor_factoring(n_bits: int) -> LogicalResources:
    """Shor's algorithm for factoring an n_bits RSA modulus.

    Logical qubit count follows the common ~2n + O(1) coset-representation
    estimate. The Toffoli count for modular exponentiation scales ~n^3; we
    convert Toffolis to T gates with the standard factor of 4.
    """
    logical_qubits = 2 * n_bits + 3
    toffoli = 0.3 * (n_bits ** 3)          # order-of-magnitude coefficient
    t_count = 4.0 * toffoli
    return LogicalResources(
        logical_qubits=logical_qubits,
        t_count=t_count,
        algorithm="Shor (integer factoring)",
        rationale=f"~2n+3 logical qubits and ~n^3 Toffolis for n={n_bits}-bit modulus.",
    )


def grover_search(n_qubits_search_space: int) -> LogicalResources:
    """Grover search over a 2^n item space (e.g. symmetric-key brute force)."""
    iterations = (math.pi / 4) * math.sqrt(2 ** n_qubits_search_space)
    # Assume an oracle costing ~O(n) Toffolis per iteration (problem dependent).
    toffoli_per_iter = 10 * n_qubits_search_space
    t_count = 4.0 * iterations * toffoli_per_iter
    return LogicalResources(
        logical_qubits=n_qubits_search_space + 5,
        t_count=t_count,
        algorithm="Grover (unstructured search)",
        rationale=f"~(pi/4)*2^(n/2) iterations over a 2^{n_qubits_search_space} space.",
    )


def quantum_chemistry_vqe(n_orbitals: int) -> LogicalResources:
    """Ground-state energy estimation via qubitized quantum phase estimation.

    Used as a stand-in for pharma / materials chemistry workloads. Logical
    qubits scale ~linearly with spin-orbitals; the T-count of block-encoding a
    chemistry Hamiltonian scales roughly ~N^3 with the number of orbitals.
    """
    logical_qubits = 2 * n_orbitals + 10
    t_count = 5.0e2 * (n_orbitals ** 3)
    return LogicalResources(
        logical_qubits=logical_qubits,
        t_count=t_count,
        algorithm="Quantum phase estimation (chemistry)",
        rationale=f"~2N logical qubits and ~N^3 T gates for N={n_orbitals} spin-orbitals.",
    )


def qaoa_optimization(n_variables: int, depth_p: int = 3) -> LogicalResources:
    """QAOA for combinatorial optimization (e.g. finance / logistics).

    QAOA is a NISQ-friendly algorithm, so the fault-tolerant T-count is modest;
    we expose it for completeness and to show domain-to-algorithm routing.
    """
    logical_qubits = n_variables
    # Each layer applies ~n^2 two-qubit rotations; synthesising each rotation
    # to precision eps needs ~ (a + b log2(1/eps)) T gates. Use eps=1e-3.
    rotations = depth_p * (n_variables ** 2)
    t_per_rotation = 1.15 * math.log2(1e3) + 9.2
    t_count = rotations * t_per_rotation
    return LogicalResources(
        logical_qubits=logical_qubits,
        t_count=t_count,
        algorithm="QAOA (combinatorial optimization)",
        rationale=f"p={depth_p} layers, ~n^2 rotations/layer for n={n_variables} variables.",
    )


ALGORITHM_MODELS = {
    "shor": shor_factoring,
    "grover": grover_search,
    "chemistry": quantum_chemistry_vqe,
    "qaoa": qaoa_optimization,
}


# ---------------------------------------------------------------------------
# Surface-code (hardware) overhead model
# ---------------------------------------------------------------------------

@dataclass
class HardwareEstimate:
    code_distance: int
    physical_qubits_per_logical: int
    physical_qubits_total: int
    runtime_seconds: float
    runtime_human: str


def _code_distance(t_count: float,
                   logical_qubits: int,
                   physical_error_rate: float,
                   target_error: float) -> int:
    """Pick a surface-code distance d so total logical error stays below target.

    Logical error per round ~ 0.1 * (p / p_threshold)^((d+1)/2), with a surface
    code threshold p_threshold ~ 1e-2. We require the per-logical-operation error
    to keep total error below target_error across all operations.
    """
    p_threshold = 1e-2
    # Total error budget spread across (t_count * logical_qubits) operations.
    total_ops = max(t_count * logical_qubits, 1.0)
    per_op_target = target_error / total_ops

    for d in range(3, 1001, 2):              # distances are odd
        logical_err = 0.1 * (physical_error_rate / p_threshold) ** ((d + 1) / 2)
        if logical_err < per_op_target:
            return d
    return 1001


def estimate_hardware(logical: LogicalResources,
                      physical_error_rate: float = 1e-3,
                      target_error: float = 1e-2,
                      cycle_time_ns: float = 1000.0,
                      t_factories: int = 1) -> HardwareEstimate:
    """Convert logical resources into physical-qubit and runtime estimates."""
    d = _code_distance(logical.t_count, logical.logical_qubits,
                       physical_error_rate, target_error)

    # A distance-d surface-code logical qubit needs ~2*d^2 physical qubits
    # (data + measurement). Add a flat ~50% overhead for routing / magic-state
    # factories feeding the computation.
    phys_per_logical = 2 * d * d
    data_qubits = phys_per_logical * logical.logical_qubits
    physical_total = int(data_qubits * 1.5)

    # Runtime: each T gate is consumed at the rate magic-state factories can
    # produce them. One distilled state takes ~ d surface-code cycles; multiple
    # factories run in parallel.
    cycles = logical.t_count * d / max(t_factories, 1)
    runtime_seconds = cycles * (cycle_time_ns * 1e-9)

    return HardwareEstimate(
        code_distance=d,
        physical_qubits_per_logical=phys_per_logical,
        physical_qubits_total=physical_total,
        runtime_seconds=runtime_seconds,
        runtime_human=_humanize_seconds(runtime_seconds),
    )


def _humanize_seconds(s: float) -> str:
    if s < 60:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{s/60:.1f} min"
    if s < 86400:
        return f"{s/3600:.1f} hours"
    if s < 86400 * 365:
        return f"{s/86400:.1f} days"
    return f"{s/(86400*365):.1f} years"


# ---------------------------------------------------------------------------
# Top-level combined estimate
# ---------------------------------------------------------------------------

@dataclass
class ResourceEstimate:
    logical: LogicalResources
    hardware: HardwareEstimate
    assumptions: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "logical": asdict(self.logical),
            "hardware": asdict(self.hardware),
            "assumptions": self.assumptions,
        }


def run_estimate(algorithm_key: str,
                 size_param: int,
                 *,
                 physical_error_rate: float = 1e-3,
                 target_error: float = 1e-2,
                 extra: Optional[dict] = None) -> ResourceEstimate:
    """End-to-end deterministic estimate for one (algorithm, size) pair."""
    if algorithm_key not in ALGORITHM_MODELS:
        raise ValueError(
            f"Unknown algorithm '{algorithm_key}'. "
            f"Known: {sorted(ALGORITHM_MODELS)}"
        )
    model = ALGORITHM_MODELS[algorithm_key]
    extra = extra or {}
    logical = model(size_param, **extra) if extra else model(size_param)
    hardware = estimate_hardware(
        logical,
        physical_error_rate=physical_error_rate,
        target_error=target_error,
    )
    return ResourceEstimate(
        logical=logical,
        hardware=hardware,
        assumptions={
            "physical_error_rate": physical_error_rate,
            "target_total_error": target_error,
            "surface_code_threshold": 1e-2,
            "cycle_time_ns": 1000.0,
            "note": "First-order textbook approximations; orders of magnitude only.",
        },
    )
