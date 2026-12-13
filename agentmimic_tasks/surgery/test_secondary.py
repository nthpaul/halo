"""The optional follow-up cannot reuse the 200 earlier math items."""

import json

import pytest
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
