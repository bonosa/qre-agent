# QRE-Agent — LLM-Orchestrated Quantum Resource Estimation

An **agentic workflow** that turns a plain-English description of a quantum
computing problem into a fault-tolerant **resource estimate** — logical qubits,
T-gate count, physical qubits under a surface code, and runtime.

It is built as a **LangGraph** state machine in which a language model handles
the open-ended reasoning (what kind of problem is this? how big is it? does the
answer look sane?) while deterministic, unit-tested Python does the physics. The
goal is to show the pattern a real quantum-software team needs: **take an
expert-led, manual workflow — a researcher sizing up whether a quantum algorithm
is worth running — and turn it into an automated, scalable pipeline.**

```
   classify  ->  parametrize  ->  estimate  ->  critique  --approve-->  report
                    ^                              |
                    |---------- revise (<=2x) ------|
```

| Node | Who does it | What happens |
|------|-------------|--------------|
| `classify` | LLM | Maps the problem to a canonical algorithm (Shor / Grover / chemistry QPE / QAOA) and an application domain. |
| `parametrize` | LLM | Extracts the size parameter the estimator needs (key bits, spin-orbitals, variables…). |
| `estimate` | **deterministic** | Calls the physics tools — no LLM, fully auditable and tested. |
| `critique` | LLM + guardrail | Sanity-checks the numbers; if implausible, routes back to `parametrize` with feedback. |
| `report` | template | Emits a structured markdown brief. |

The `classify → … → critique → parametrize` feedback edge is what makes this
**agentic** rather than a one-shot chain: the system can revise its own inputs in
response to an implausible result, with a bounded retry count so it always
terminates.

## Why these pieces are split this way

LLMs are good at fuzzy mapping (free text → algorithm) and bad at arithmetic you
need to defend. So the numeric core (`estimator.py`) contains **zero** LLM calls:
it is pure functions with unit tests, and you can audit every formula. The model
orchestrates; the physics is deterministic. That separation is the whole design
philosophy.

## Quick start

```bash
pip install -r requirements.txt

# Runs offline out of the box (rule-based stand-in for the model, no API key):
python -m qre_agent.cli "Factor a 2048-bit RSA modulus" --trace

# Use a live model instead:
export ANTHROPIC_API_KEY=sk-...
python -m qre_agent.cli "Estimate the ground-state energy of FeMoco"

# Demo across cryptography / chemistry / finance / search:
python examples/run_example.py
```

Example output (offline mode, RSA-2048):

```
Logical qubits: 4,099
T-gate count: 1.031e+10
Code distance: 29
Total physical qubits: 10,341,777
Estimated runtime: 3.5 days
```

For reference, the published Gidney–Ekerå (2019) analysis of factoring RSA-2048
lands around 20 million physical qubits in a few hours — so this first-order
model is in the right order of magnitude, which is all it claims to be.

## Offline-first design

If no `ANTHROPIC_API_KEY` is set, `LLMClient` falls back to a deterministic
keyword router. That keeps the example and the test suite **fully runnable in CI
with no network and no secrets**, while the same graph runs against a live model
when a key is present. Designing for a hermetic, fast test loop was deliberate.

```bash
python tests/test_estimator.py     # all offline, no API key required
```

## What this is and is not

- **Is:** a demonstration of agentic LLM orchestration over a scientific
  estimation task, with a clean tool/LLM boundary and a self-correcting loop.
- **Is not:** a production resource estimator. The physics formulas are
  first-order textbook approximations (surface-code overhead ≈ 2·d² physical
  qubits per logical qubit; Shor ≈ 2n+3 logical qubits and ~n³ Toffolis; etc.).
  For real work you would reach for a tool like the Azure Quantum Resource
  Estimator or a hand analysis. Every report says so.

## Layout

```
qre_agent/
  estimator.py   # deterministic physics — the tools (unit-tested)
  llm.py         # provider-agnostic LLM wrapper + offline mock
  graph.py       # the LangGraph agentic workflow
  cli.py         # command-line entry point
examples/run_example.py
tests/test_estimator.py
```

## Roadmap

- Swap the hand-rolled formulas for a call into a real estimator backend behind
  the same tool interface.
- Add a retrieval node so the agent can ground algorithm choice in the
  literature (RAG over arXiv quantum-algorithms papers).
- Expose the graph behind a small API so multiple estimates can be batched on
  GPU/HPC infrastructure.

---

MIT licensed. Built as a learning project at the intersection of AI agents and
quantum computing.
