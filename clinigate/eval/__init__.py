"""RAGAS evaluation slice: versioned golden datasets + Ollama-judged harness.

Heavy dependencies (ragas, litellm, langchain-community) are imported lazily
inside the real judge, so importing this package stays cheap and offline
tests never touch them.
"""
from clinigate.eval.golden import REQUIRED_FIELDS, load_golden, load_golden_file
from clinigate.eval.harness import DEFAULT_JUDGE_MODEL, RAGAS_METRICS, run_eval

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "RAGAS_METRICS",
    "REQUIRED_FIELDS",
    "load_golden",
    "load_golden_file",
    "run_eval",
]
