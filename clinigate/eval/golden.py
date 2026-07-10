"""Versioned golden eval datasets with provenance (seeded from ragcore).

A golden item is ``{id, question, ground_truth, source_ids, rationale,
author, date}`` — the extra fields document WHY each question exists and
WHAT corpus content answers it. ``clinigate eval run`` consumes golden v1
by default (``--dataset`` still overrides). See ``golden/MANIFEST.md`` for
provenance and the append-only versioning policy.
"""
from __future__ import annotations

import json
from pathlib import Path

GOLDEN_DIR = Path(__file__).parent / "golden"

REQUIRED_FIELDS = {"id", "question", "ground_truth", "source_ids",
                   "rationale", "author", "date"}


def load_golden_file(path: str | Path) -> list[dict]:
    """Load and validate a golden .jsonl file. Raises on malformed items."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no golden dataset file at {path}")
    items: list[dict] = []
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{n} is not valid JSON: {e}") from e
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{n} must be a JSON object, got {type(item).__name__}")
        missing = REQUIRED_FIELDS - set(item)
        if missing:
            raise ValueError(f"{path.name}:{n} missing fields: {sorted(missing)}")
        items.append(item)
    return items


def load_golden(version: str = "v1") -> list[dict]:
    """Load and validate a packaged golden dataset version."""
    path = GOLDEN_DIR / f"{version}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no golden dataset {version!r} at {path}")
    return load_golden_file(path)
