"""All numeric and structural details must stay constant when renaming joints."""

import hashlib
import re

import joint_labels as labels
import numpy as np
import pytest
from surgery_hw import reference_edit


def test_names_are_interchangeable_and_the_same_edit_is_still_exact():
    items = labels.locked_items()
    assert len(items) == 60
    for it in [next(i for i in items if i.recipe.endswith(x)) for x in ("direct", "linkage")]:
        original = labels.manual(it, "familiar")
        swapped = labels.manual(it, "swapped")
        codes = labels.manual(it, "codes")
        assert len(set(re.findall(r"\bJ\d\d\b", codes))) == 12
        assert "_joint" not in codes
        assert swapped == original.replace("left_", "swap_").replace("right_", "left_").replace("swap_", "right_")
        reference = reference_edit(it.weights(), it)
        for text in (original, swapped, codes):
            assert labels.canonical(text) == original
            measured = labels.reader(text, it.weights())
            assert measured.keys() == reference.keys()
            assert all(np.array_equal(measured[k], reference[k]) for k in measured)
        with pytest.raises(ValueError, match="distinct"):
            labels.canonical(original.replace(labels.JOINTS[1], labels.JOINTS[0]))
        with pytest.raises(ValueError, match="unknown"):
            labels.manual(it, "invalid")


def test_effects_are_paired_on_each_wiring_and_seed(monkeypatch):
    cases = labels.locked_items()[:2]
    rows = []
    for arm, requests in labels.prompts(cases).items():
        for seed in labels.RUN_SEEDS:
            for index, q in enumerate(requests):
                passed = arm == "familiar" or (arm == "codes" and index == 1)
                rows.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "request_seed": seed * 1_000_003 + index,
                        "item_id": q["item_id"],
                        "recipe": q["recipe"],
                        "prompt_sha256": hashlib.sha256(q["prompt"].encode()).hexdigest(),
                        "answer_sha256": "0" * 64,
                        "finish_reason": "stop",
                        "completion_tokens": 50,
                        "score": float(passed),
                        "error": None if passed else "failed",
                    }
                )
    effects = labels.recount(rows, cases)["pass_rate_change"]
    assert effects["swapped"]["interval_95"] == [-1, -1]
    assert effects["codes"]["delta"] == -0.5
    assert effects["codes"]["problems_down"] == 1
    with pytest.raises(ValueError, match="three"):
        labels.recount(rows[:-1], cases)
    rows[0]["prompt_sha256"] = rows[-1]["prompt_sha256"]
    with pytest.raises(ValueError, match="invalid result"):
        labels.recount(rows, cases)
    monkeypatch.setattr(labels, "PROMPTS_SHA256", "wrong")
    with pytest.raises(ValueError, match="unexpected labels"):
        labels.locked_items()
