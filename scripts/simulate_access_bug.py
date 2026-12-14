"""Simulate a bad PR that breaks access control, to show the eval gate catches it.

Patches the role filter in memory so every role acts as executive, then runs the evals
with the fake LLM. Nothing on disk changes. Expect leak_rate FAILED and exit code 1.

    python -m scripts.simulate_access_bug
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import rag.retriever as retriever
import rag.stores as stores

_BUGGY_ROLE = "executive"  # sees every document


def apply_bug() -> None:
    """Simulate a regression that ignores the caller's role in all three filter layers."""
    buggy_key = lambda role: f"role_{_BUGGY_ROLE}"  # noqa: E731
    stores.role_key = buggy_key                        # vector-store post-filter
    retriever.role_key = buggy_key                     # final AccessViolation check
    stores.build_filter = lambda role: {buggy_key(role): True}  # Chroma `where`
    original = stores.KeywordIndex._bm25_for
    stores.KeywordIndex._bm25_for = lambda self, role: original(self, _BUGGY_ROLE)  # BM25 leg


def main() -> int:
    apply_bug()
    from evals.run_evals import main as run_evals  # import after patching

    print("Simulating an access-control regression (in memory only)...", file=sys.stderr)
    # Write results to a throwaway dir so the leaky run never overwrites evals/results/.
    with tempfile.TemporaryDirectory() as tmp:
        code = run_evals(["--provider", "fake", "--out", str(Path(tmp) / "results.json")])
    verdict = "CAUGHT (CI would fail)" if code == 1 else "NOT CAUGHT, investigate"
    print(f"\nEval exit code {code}: regression {verdict}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
