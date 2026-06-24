"""QRE-Agent: an LLM-orchestrated agent for quantum resource estimation."""

from .estimator import run_estimate, ResourceEstimate
from .graph import build_graph, estimate_problem
from .llm import LLMClient

__all__ = [
    "run_estimate",
    "ResourceEstimate",
    "build_graph",
    "estimate_problem",
    "LLMClient",
]
__version__ = "0.1.0"
