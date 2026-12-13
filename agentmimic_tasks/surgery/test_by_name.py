"""The controller order and the printed order of the named angle rows are independent."""

import ast
import hashlib
import json
from collections import Counter

import by_name
import pytest
import verify_transfer
from surgery_hw_prompt import render
from surgery_task import STANCE
from teach_edits import source_items


def test_full_curriculum_copies_the_values_in_their_respective_orders():
    items = source_items(True)
    data, metadata = by_name.build()
    assert len(data) == len(metadata) == len(items) == 630
    assert len({r["prompt_sha256"] for r in metadata}) == 630
    counts = Counter()
    for item, example, info in zip(items, data, metadata, strict=True):
        user, assistant = example["messages"]
        text = user["content"]
        assert info["id"] == item.item_id
        assert info["prompt_sha256"] == hashlib.sha256(text.encode()).hexdigest()
        assert user["role"] == "user" and assistant["role"] == "assistant" and example["reasoning_effort"] == "low"
        assert text == by_name.training_prompt(item)
        assert item.network != "g1" and 6 <= len(item.target.joints) <= 10
        assert text.split("ROBOT B:")[0] == render(item).split("ROBOT B:")[0]
        assert text.split("Observation blocks,")[1] == render(item).split("Observation blocks,")[1]
        homes = text.split("per joint:\n")[1].split("\n\n")[0].splitlines()
        names = [v.strip().split(":")[0] for v in homes]
        expected = {j: (home, STANCE[j]) for j, home in zip(item.target.joints, item.target.home, strict=True)}
        assert set(names) == set(expected)
        for j, line in zip(names, homes, strict=True):
            h, s = expected[j]
            assert line == f"  {j}: home {h:g}, standing {s:g}"
        shuffled = names != list(item.source.joints)
        assert shuffled == info["shuffled"]
        counts[info["motor_format"], shuffled] += 1
        program = assistant["content"].removeprefix("```python\n").removesuffix("\n```")
        assert "then zero and stance in joint order" not in program
        assert "T = np.zeros((weights[first].shape[1], width))" in program
        edit = ast.parse(program).body[-1]
        assert edit.name == "edit"
        fields = {
            v.targets[0].id: ast.literal_eval(v.value)
            for v in edit.body
            if isinstance(v, ast.Assign)
            and isinstance(v.targets[0], ast.Name)
            and v.targets[0].id in ("names", "angles")
        }
        assert fields["names"] == list(item.source.joints)
        assert list(fields["angles"]) == names
        assert fields["angles"] == expected
    assert len(counts) == 6 and min(counts.values()) >= 20


def test_unrecognized_document_fails_loudly():
    with pytest.raises(ValueError):
        by_name.reprint("empty", "table", [0, 1])


def test_verifier_matches_the_training_printer_and_refuses_other_inputs(tmp_path, monkeypatch):
    data, metadata = by_name.build()
    i = next(k for k, info in enumerate(metadata) if info["shuffled"])
    (tmp_path / "train.jsonl").write_text(json.dumps(data[i]) + "\n")
    (tmp_path / "provenance.jsonl").write_text(json.dumps(metadata[i]) + "\n")
    monkeypatch.setattr(verify_transfer, "score_completion", lambda text, item: {"error": None, "score": 1.0})
    verify_transfer.verify(tmp_path, expected_rows=1, by_name=True)
    with pytest.raises(ValueError, match="message mismatch"):
        verify_transfer.verify(tmp_path, expected_rows=1)
