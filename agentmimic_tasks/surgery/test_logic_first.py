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


def test_specialize_each_solution_for_the_input_layer_given_in_the_manual():
    rows, _ = build(extended=True)
    counts = {"lstm": 0, "mlp": 0}
    for row in rows:
        user, assistant = row["messages"]
        prompt, answer = user["content"], assistant["content"]
        original = logic_first(answer)
        named = logic_first(answer, prompt=prompt)
        assert original.split("    last = ")[1] == named.split("    last = ")[1]
        assert original.split("    recurrent = ")[0] == named.split("    first = ")[0]
        assert "recurrent" not in named
        if "lstm.weight_ih_l0" in prompt:
            counts["lstm"] += 1
            assert "first = 'lstm.weight_ih_l0'" in named
            assert "prefix = 'actor'" in named
            assert "mlp." not in named
        else:
            counts["mlp"] += 1
            assert "first = 'mlp.0.weight'" in named
            assert "prefix = 'mlp'" in named
            assert "lstm." not in named
        assert "bias = first.replace('weight', 'bias')" in named
    assert counts == {"lstm": 308, "mlp": 322}


@pytest.mark.parametrize("prompt", ["", "lstm.weight_ih_l0 and mlp.0.weight"])
def test_specialization_requires_unambiguous_input_layer(prompt):
    rows, _ = build()
    with pytest.raises(ValueError, match="input layer"):
        logic_first(rows[0]["messages"][1]["content"], prompt=prompt)
