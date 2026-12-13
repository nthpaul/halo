"""The optional follow-up cannot reuse the 200 earlier math items."""

import contextlib
import hashlib
import json
from types import SimpleNamespace

import pytest
import secondary
from instruction_check import evaluate_one, totals
from secondary import load_cases


def test_followup_selection_rejects_reordering_and_overlap(tmp_path):
    path = tmp_path / "math.jsonl"
    rows = [{"item_id": f"gsm8k-test-{i:04d}", "prompt": str(i), "answer": str(i)} for i in range(200, 1319)]

    def save(items):
        path.write_text("".join(json.dumps(item) + "\n" for item in items))

    save(rows)
    cases, manifest = load_cases(tmp_path, remaining_math=True)
    assert cases == {"math": rows}
    assert manifest["math"]["cases"] == 1119
    assert len(manifest["math"]["sha256"]) == 64
    for bad in (rows[1:], rows[::-1], [rows[1], *rows[1:]], [{**rows[0], "item_id": "gsm8k-test-0199"}, *rows[1:]]):
        save(bad)
        with pytest.raises(ValueError):
            load_cases(tmp_path, remaining_math=True)


def test_instruction_check_excludes_out_of_order_or_rewritten_inputs(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        load_cases(tmp_path, remaining_math=True, instructions=True)
    rows = [{"item_id": f"if-{i}", "prompt": f"Question {i}"} for i in range(541)]
    (tmp_path / "instructions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="digest"):
        load_cases(tmp_path, remaining_math=False, instructions=True)


def test_strict_prompt_score_requires_every_constraint_and_preserves_cutoffs():
    ref = SimpleNamespace(key=37, prompt="Test", instruction_id_list=["a", "b"])

    def official(item, text):
        assert item is ref and list(text) == ["Test"]
        flags = [True, text["Test"] == "two"]
        return SimpleNamespace(follow_instruction_list=flags, follow_all_instructions=all(flags))

    row = {
        "item_id": "if-37",
        "content": "one",
        "finish_reason": "stop",
        "completion_tokens": 21,
        "seed": 1,
        "request_seed": 1_000_004,
        "prompt_sha256": "532eaabd9574880dbf76b9b8cc00832c20a6ec113d682299550d7a6e0f345e25",
        "model": "sample",
    }
    partial = evaluate_one(ref, row, 1, 1, "sample", official)
    truncated = evaluate_one(ref, {**row, "content": "two", "finish_reason": "length"}, 1, 1, "sample", official)
    assert "content" not in partial and "prompt" not in partial
    numbers = totals([partial, truncated])
    assert numbers["correct"] == 1 and numbers["complete_correct"] == 0
    assert numbers["attempts"] == 2 and numbers["truncated"] == 1
    assert numbers["instructions_met"] == 3 and numbers["instructions"] == 4
    for key, wrong in [
        ("seed", 0),
        ("request_seed", 1),
        ("prompt_sha256", "wrong"),
        ("item_id", "if-38"),
        ("finish_reason", "other"),
        ("completion_tokens", 4097),
        ("model", "other"),
    ]:
        with pytest.raises(ValueError):
            evaluate_one(ref, {**row, key: wrong}, 1, 1, "sample", official)


def test_sampling_rejects_misassigned_request(tmp_path, monkeypatch):
    item = {"item_id": "x", "prompt": "first"}
    (tmp_path / "diagnosis.jsonl").write_bytes(secondary.encode([item]))
    row = {
        "item_id": "x",
        "content": "",
        "model": "base",
        "seed": 0,
        "request_seed": 1,
        "recipe": None,
        "completion_tokens": 0,
        "finish_reason": "stop",
        "prompt_sha256": hashlib.sha256(b"first").hexdigest(),
    }
    monkeypatch.setattr(secondary, "COUNTS", {"diagnosis": 1})
    monkeypatch.setattr(secondary, "serve", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(secondary, "sample", lambda *args: [row])
    with pytest.raises(ValueError, match="request"):
        secondary.run(tmp_path / "run", tmp_path, "base", "new")
