"""
The agentic workflow, built as a LangGraph state machine.

Pipeline:

    classify  ->  parametrize  ->  estimate  ->  critique  --(approve)-->  report
                      ^                              |
                      |-------(revise, <=2x)---------|

* classify   - LLM maps the natural-language problem to a canonical algorithm
               (shor / grover / chemistry / qaoa) and a domain.
* parametrize - LLM extracts the single size parameter the estimator needs
               (key bits, spin-orbitals, variables, ...).
* estimate   - DETERMINISTIC tool call into estimator.run_estimate. No LLM here;
               the physics is auditable and unit-tested.
* critique   - LLM sanity-checks the numbers. If they look implausible it sends
               control back to parametrize with feedback (bounded retries). This
               feedback loop is what makes the workflow "agentic" rather than a
               straight pipeline.
* report     - formats a structured markdown brief.

The graph carries a typed state dict; each node returns a partial update, which
is LangGraph's reducer-style contract.
"""

from __future__ import annotations

from typing import Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from .estimator import run_estimate, ResourceEstimate
from .llm import LLMClient


class AgentState(TypedDict, total=False):
    problem: str                  # user's natural-language description
    algorithm: str                # classified algorithm key
    domain: str                   # application domain
    size_param: int               # extracted problem size
    estimate: ResourceEstimate    # deterministic result object
    approved: bool                # critic verdict
    critique_note: str            # critic feedback, fed back on revision
    revisions: int                # retry counter (bounds the loop)
    report: str                   # final markdown brief
    trace: list                   # human-readable log of each node


MAX_REVISIONS = 2


def build_graph(llm: Optional[LLMClient] = None):
    llm = llm or LLMClient()

    def _log(state: AgentState, msg: str) -> list:
        return state.get("trace", []) + [msg]

    # --- node: classify -----------------------------------------------------
    def classify(state: AgentState) -> AgentState:
        out = llm.json(
            system="You are a quantum algorithms expert. Reply with one JSON "
                   "object: {\"algorithm\": one of [shor, grover, chemistry, "
                   "qaoa], \"domain\": short string, \"reasoning\": short string}.",
            user=f"Classify which quantum algorithm best fits this problem and "
                 f"the application domain.\n\nProblem: {state['problem']}",
        )
        return {
            "algorithm": out.get("algorithm", "chemistry"),
            "domain": out.get("domain", "general"),
            "trace": _log(state, f"classify -> {out.get('algorithm')} "
                                 f"({out.get('domain')})"),
        }

    # --- node: parametrize --------------------------------------------------
    def parametrize(state: AgentState) -> AgentState:
        hint = ""
        if state.get("critique_note"):
            hint = (f"\n\nA previous estimate was rejected with this note: "
                    f"{state['critique_note']}. Re-extract a more appropriate size.")
        out = llm.json(
            system="Extract the single integer size parameter the estimator "
                   "needs (RSA key bits for shor; search-space qubits for grover; "
                   "spin-orbitals for chemistry; variables for qaoa). Reply with "
                   "one JSON object: {\"size_param\": int, \"reasoning\": string}.",
            user=f"Algorithm: {state['algorithm']}. Extract the size parameter."
                 f"\n\nProblem: {state['problem']}{hint}",
        )
        return {
            "size_param": int(out.get("size_param", 50)),
            "trace": _log(state, f"parametrize -> size={out.get('size_param')}"),
        }

    # --- node: estimate (deterministic tool) --------------------------------
    def estimate(state: AgentState) -> AgentState:
        est = run_estimate(state["algorithm"], state["size_param"])
        return {
            "estimate": est,
            "trace": _log(
                state,
                f"estimate -> {est.logical.logical_qubits} logical qubits, "
                f"{est.hardware.physical_qubits_total:,} physical, "
                f"runtime {est.hardware.runtime_human}",
            ),
        }

    # --- node: critique -----------------------------------------------------
    def critique(state: AgentState) -> AgentState:
        est = state["estimate"]
        flag = ""
        # Cheap deterministic guardrail the LLM can react to.
        if est.hardware.physical_qubits_total > 1e12 or state["size_param"] <= 0:
            flag = " The figure looks implausible for near/mid-term hardware."
        out = llm.json(
            system="You review quantum resource estimates for sanity. Reply with "
                   "one JSON object: {\"approve\": bool, \"issue\": string, "
                   "\"reasoning\": string}.",
            user=f"Critique this estimate. Problem: {state['problem']}. "
                 f"Algorithm: {state['algorithm']}, size {state['size_param']}, "
                 f"{est.logical.logical_qubits} logical qubits, "
                 f"{est.hardware.physical_qubits_total} physical qubits.{flag}",
        )
        approve = bool(out.get("approve", True)) and not flag
        return {
            "approved": approve,
            "critique_note": out.get("issue", "") or flag,
            "revisions": state.get("revisions", 0) + (0 if approve else 1),
            "trace": _log(state, f"critique -> {'approved' if approve else 'revise'}"),
        }

    # --- conditional edge after critique ------------------------------------
    def route_after_critique(state: AgentState) -> str:
        if state.get("approved"):
            return "report"
        if state.get("revisions", 0) >= MAX_REVISIONS:
            return "report"      # give up gracefully rather than loop forever
        return "parametrize"

    # --- node: report -------------------------------------------------------
    def report(state: AgentState) -> AgentState:
        return {
            "report": _format_report(state),
            "trace": _log(state, "report -> done"),
        }

    g = StateGraph(AgentState)
    g.add_node("classify", classify)
    g.add_node("parametrize", parametrize)
    g.add_node("estimate", estimate)
    g.add_node("critique", critique)
    g.add_node("report", report)

    g.add_edge(START, "classify")
    g.add_edge("classify", "parametrize")
    g.add_edge("parametrize", "estimate")
    g.add_edge("estimate", "critique")
    g.add_conditional_edges("critique", route_after_critique,
                            {"parametrize": "parametrize", "report": "report"})
    g.add_edge("report", END)

    return g.compile()


def _format_report(state: AgentState) -> str:
    est = state["estimate"]
    lg, hw = est.logical, est.hardware
    lines = [
        f"# Quantum Resource Estimate",
        "",
        f"**Problem:** {state['problem']}",
        f"**Domain:** {state.get('domain', 'n/a')}",
        f"**Algorithm:** {lg.algorithm}",
        f"**Size parameter:** {state['size_param']}",
        "",
        "## Logical resources",
        f"- Logical qubits: **{lg.logical_qubits:,}**",
        f"- T-gate count: **{lg.t_count:.3e}**",
        f"- Basis: {lg.rationale}",
        "",
        "## Physical / fault-tolerant resources (surface code)",
        f"- Code distance: **{hw.code_distance}**",
        f"- Physical qubits per logical qubit: {hw.physical_qubits_per_logical:,}",
        f"- Total physical qubits: **{hw.physical_qubits_total:,}**",
        f"- Estimated runtime: **{hw.runtime_human}**",
        "",
        "## Assumptions",
    ]
    for k, v in est.assumptions.items():
        lines.append(f"- {k}: {v}")
    lines += ["", "_First-order approximation. Treat as order-of-magnitude, "
              "not a hardware procurement spec._"]
    return "\n".join(lines)


def estimate_problem(problem: str, llm: Optional[LLMClient] = None) -> AgentState:
    """Convenience entry point: run the full graph on one problem string."""
    app = build_graph(llm)
    return app.invoke({"problem": problem, "revisions": 0, "trace": []})
