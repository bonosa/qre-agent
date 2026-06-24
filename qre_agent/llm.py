"""
Thin LLM wrapper used by the agent nodes.

Two design goals worth calling out in an interview:

1. Provider-agnostic: the rest of the codebase depends only on `LLMClient.json()`,
   not on any vendor SDK. Swapping Anthropic for another provider touches this one
   file.

2. Runs offline: if no API key is present (or `mock=True`), a deterministic rule
   based stub stands in for the model. That keeps the example and the unit tests
   runnable in CI with no network and no secrets, while the real path exercises a
   live model. Designing for a fast, hermetic test loop is the point.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional


class LLMClient:
    def __init__(self, model: str = "claude-sonnet-4-6", mock: Optional[bool] = None):
        self.model = model
        if mock is None:
            mock = not os.environ.get("ANTHROPIC_API_KEY")
        self.mock = mock
        self._client = None
        if not self.mock:
            try:
                import anthropic  # imported lazily so the package installs without it
                self._client = anthropic.Anthropic()
            except Exception:
                # Fall back to mock rather than crashing if the SDK is missing.
                self.mock = True

    def json(self, system: str, user: str) -> dict:
        """Call the model and parse a single JSON object from its reply."""
        if self.mock:
            return _mock_response(user)

        msg = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in msg.content if block.type == "text")
        return _extract_json(text)


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply, tolerating code fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in model reply: {text[:200]!r}")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------------------
# Deterministic offline stand-in
# ---------------------------------------------------------------------------
# Keyword routing that mimics what the real model returns, so the whole graph
# can run without a network. Intentionally simple -- the real classification
# quality comes from the live model.

def _mock_response(user: str) -> dict:
    u = user.lower()

    if "classify" in u or "which algorithm" in u:
        # Word-boundary matching so e.g. "factor" does not fire on "cofactor".
        def hits(words):
            return sum(1 for w in words
                       if re.search(rf"\b{re.escape(w)}\b", u))

        scores = {
            ("shor", "cryptography"): hits(
                ["rsa", "factor", "factoring", "crypto", "cryptography",
                 "encryption", "decrypt", "modulus"]),
            ("chemistry", "pharma/materials"): hits(
                ["molecule", "molecular", "drug", "protein", "catalyst",
                 "cofactor", "material", "materials", "chemistry", "ground-state",
                 "orbital", "orbitals", "energy", "binding"]),
            ("qaoa", "finance/optimization"): hits(
                ["portfolio", "optimize", "optimization", "schedule",
                 "scheduling", "route", "routing", "logistics", "finance",
                 "asset", "assets", "constraint", "constraints"]),
            ("grover", "search/cryptography"): hits(
                ["search", "database", "brute-force", "unstructured", "key"]),
        }
        (algo, domain), best = max(scores.items(), key=lambda kv: kv[1])
        if best == 0:
            algo, domain = "chemistry", "general"
        return {"algorithm": algo, "domain": domain,
                "reasoning": "keyword-routed (mock)"}

    if "parameter" in u or "size" in u or "extract" in u:
        nums = [int(x) for x in re.findall(r"\b(\d{1,6})\b", user)]
        size = nums[0] if nums else 50
        return {"size_param": size, "reasoning": f"picked {size} (mock)"}

    if "critique" in u or "sanity" in u or "review" in u:
        # Approve unless the prompt itself flags an implausible figure.
        approve = "implausible" not in u
        return {"approve": approve,
                "issue": "" if approve else "size parameter looks out of range",
                "reasoning": "mock review"}

    return {"reasoning": "mock default"}
