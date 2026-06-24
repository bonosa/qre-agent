"""Command-line interface: `python -m qre_agent.cli "<problem>"`."""

from __future__ import annotations

import argparse
import sys

from .graph import estimate_problem
from .llm import LLMClient


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="LLM-orchestrated quantum resource estimator (LangGraph)."
    )
    parser.add_argument("problem", help="Natural-language description of the "
                                        "quantum problem to estimate.")
    parser.add_argument("--model", default="claude-sonnet-4-6",
                        help="LLM model name (when an API key is set).")
    parser.add_argument("--mock", action="store_true",
                        help="Force offline rule-based mode (no API key needed).")
    parser.add_argument("--trace", action="store_true",
                        help="Print the agent's node-by-node trace.")
    args = parser.parse_args(argv)

    llm = LLMClient(model=args.model, mock=True if args.mock else None)
    state = estimate_problem(args.problem, llm=llm)

    print(state["report"])
    if args.trace:
        print("\n--- agent trace ---")
        for step in state.get("trace", []):
            print(f"  {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
