"""Exact, self-contained grading of the supplemental probes."""

import json

import gsm8k
import pytest
from retention import matches, math_part, science_items, tool_items


def test_math_sample_and_followup_cover_all_rows_in_order():
    examples = [gsm8k.GsmItem(f"gsm8k-test-{i:04d}", f"Question {i}", str(i)) for i in range(gsm8k.SPLIT_SIZE)]
    prefix = math_part(examples[:200], remaining=False)
    suffix = math_part(examples, remaining=True)
    assert (len(prefix), len(suffix)) == (200, 1119)
    assert [row["item_id"] for row in prefix + suffix] == [ex.item_id for ex in examples]
    assert suffix[0] == {"item_id": "gsm8k-test-0200", "prompt": gsm8k.render(examples[200]), "answer": "200"}
    for broken in (examples[:200], examples[:-1], examples[::-1], [examples[1], *examples[1:]]):
        with pytest.raises(ValueError):
            math_part(broken, remaining=True)


def test_json_checks_all_fields_and_types():
    rows = tool_items()
    assert len({r["prompt"] for r in rows}) == 60
    for row in rows:
        assert matches("tools", row, json.dumps(row["answer"], sort_keys=True))
        assert not matches("tools", row, "here is your tool call")
        assert not matches("tools", row, json.dumps({**row["answer"], "extra": True}))
    reserve = rows[1]["answer"]
    reserve["arguments"]["quantity"] = str(reserve["arguments"]["quantity"])
    assert not matches("tools", tool_items()[1], json.dumps(reserve))


def test_science_does_not_count_multiple_choices():
    data = {"question": "Choose 2", "id": "x", "choices": {"label": ["A", "B"], "text": ["2", "3"]}, "answerKey": "A"}
    row = science_items([{"row": data}])[0]
    assert matches("science", row, " A. ")
    assert not matches("science", row, "B or A")
    assert row["item_id"] == "arc-x"
