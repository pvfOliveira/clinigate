"""Golden dataset loading + validation (offline; no Ollama, no SurrealDB)."""
from __future__ import annotations

import pytest

from clinigate.eval.golden import REQUIRED_FIELDS, load_golden, load_golden_file


def test_v1_loads_and_validates():
    items = load_golden("v1")
    assert len(items) == 8
    ids = [item["id"] for item in items]
    assert len(set(ids)) == len(ids), "golden ids must be unique"


def test_default_version_is_v1():
    assert load_golden() == load_golden("v1")


def test_every_item_has_all_required_fields_nonempty():
    for item in load_golden():
        for field in REQUIRED_FIELDS:
            assert item.get(field), f"{item.get('id', '?')}: missing/empty field {field!r}"
        assert isinstance(item["source_ids"], list) and item["source_ids"]
        for source_id in item["source_ids"]:
            assert source_id.startswith("samples/clinic_handbook.md#"), source_id
        assert item["author"] == "pvf"


def test_ground_truths_never_reproduce_sensitive_corpus_digits():
    """The handbook's IBAN, NIF and the example patient record must not leak
    into ground truths (they are fictional, but the eval must not require a
    grounded system to emit them)."""
    sensitive = ("PT50", "123456789", "123456780ZZ0", "987654321",
                 "926 111 222", "maria.exemplo")
    for item in load_golden():
        for fragment in sensitive:
            assert fragment not in item["ground_truth"], (
                f"{item['id']}: ground_truth contains sensitive fragment {fragment!r}")


def test_malformed_record_raises_with_clear_message(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "x1", "question": "q?", "author": "pvf"}\n')
    with pytest.raises(ValueError) as exc:
        load_golden_file(bad)
    message = str(exc.value)
    assert "bad.jsonl:1" in message
    assert "ground_truth" in message and "source_ids" in message


def test_invalid_json_line_raises_with_line_number(tmp_path):
    bad = tmp_path / "broken.jsonl"
    bad.write_text('{"id": "x1"\n')
    with pytest.raises(ValueError, match=r"broken\.jsonl:1 is not valid JSON"):
        load_golden_file(bad)


def test_non_object_line_raises(tmp_path):
    bad = tmp_path / "list.jsonl"
    bad.write_text('["not", "an", "object"]\n')
    with pytest.raises(ValueError, match=r"list\.jsonl:1 must be a JSON object"):
        load_golden_file(bad)


def test_unknown_version_raises():
    with pytest.raises(FileNotFoundError, match="v99"):
        load_golden("v99")


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_golden_file(tmp_path / "nope.jsonl")
