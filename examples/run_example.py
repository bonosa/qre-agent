"""
Example: run the agent over one problem per application domain.

Runs offline by default (rule-based mock LLM). To use a live model:

    export ANTHROPIC_API_KEY=sk-...
    python examples/run_example.py --live
"""

import sys

from qre_agent.graph import estimate_problem
from qre_agent.llm import LLMClient

PROBLEMS = [
    "Factor a 2048-bit RSA modulus to break the encryption.",
    "Estimate the ground-state energy of the FeMoco nitrogenase cofactor "
    "for fertilizer catalysis (about 76 active spin-orbitals).",
    "Optimize a 60-asset investment portfolio under risk constraints.",
    "Brute-force search a 128-bit symmetric key.",
]


def main():
    live = "--live" in sys.argv
    llm = LLMClient(mock=not live)
    mode = "LIVE model" if not llm.mock else "offline mock"
    print(f"== QRE-Agent demo ({mode}) ==\n")

    for problem in PROBLEMS:
        state = estimate_problem(problem, llm=llm)
        print(state["report"])
        print("\n--- trace ---")
        for step in state["trace"]:
            print(f"  {step}")
        print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    main()
