"""Check the alternative target ordering on the exact same controllers as the table-first recipe."""

import hashlib
import json

import pytest
from logic_first import logic_first
from teach_edits import build


def test_only_the_synthetic_answer_order_changes():
    rows, origin = build(extended=True)
    templates = set()
    varying = set()
    for row, provenance in zip(rows, origin, strict=True):
        user, assistant = row["messages"]
        assert hashlib.sha256(user["content"].encode()).hexdigest() == provenance["prompt_sha256"]
        answer = assistant["content"]
        before = answer.split("def edit(weights):\n")[1].split("    names, home, stance =")[0].strip()
        assistant["content"] = logic_first(answer)
        template, rest = assistant["content"].split("def edit(weights):\n")
        assert rest.split("    return convert(")[0].strip() == before
        assert template.index("def convert(") < template.index("out[first] = weights[first] @ T")
        templates.add(template)
        varying.add(rest)
    assert len(templates) == 1 and len(varying) == len(rows) == 630
    data = "".join(json.dumps(row) + "\n" for row in rows)
    assert (
        hashlib.sha256(data.encode()).hexdigest() == "9285286b47af0162983fb6e5383d0f8883ffe82f82d11fbe893cc6d77f989aad"
    )


def test_reject_unrecognized_answer():
    with pytest.raises(ValueError):
        logic_first("def edit(weights):\n    return dict(weights)")
