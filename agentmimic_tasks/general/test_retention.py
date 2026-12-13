"""Exact, self-contained grading of the supplemental probes."""

import json

from retention import matches, science_items, tool_items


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
