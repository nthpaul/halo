"""Exercise the distinct sampling units of the two layout experiments."""

import hashlib

import format_eval
import joint_order
import layout_challenge as layouts
import numpy as np
import pytest
from layout_effects import balanced, interaction, order
from prompt_variants import question
from transfer import RUN_SEEDS, THRESHOLD, encode, read_rows


def sample(arm, items, describe, succeeds):
    return [
        {
            "arm": arm,
            "seed": seed,
            "request_seed": seed * 1_000_003 + i,
            "item_id": item.item_id,
            "recipe": item.recipe,
            "prompt_sha256": hashlib.sha256(describe(item).encode()).hexdigest(),
            "answer_sha256": "b" * 64,
            "finish_reason": "stop",
            "completion_tokens": 100,
            "score": 1.0 if succeeds(i, seed) else THRESHOLD,
            "error": None,
        }
        for seed in RUN_SEEDS
        for i, item in enumerate(items)
    ]


def test_count_each_balanced_case_in_just_one_layout(monkeypatch):
    cases = layouts.locked_items()[:4]
    monkeypatch.setattr(layouts, "locked_items", lambda: cases)
    rows = []
    for arm, winner in (("base", 1), ("trained", 3)):
        rows.extend(sample(arm, cases, lambda it: question(it, "mixed"), lambda i, s, w=winner: i == w))
    result = balanced(rows)
    assert result["paired_counts"] == {"both": 0, "neither": 6, "only_base": 3, "only_trained": 3}
    assert [v["trained"]["answers"] for v in result["layouts"].values()] == [3] * 4
    assert result["layouts"]["field"]["trained"]["passed"] == 3
    assert result["layouts"]["shuffled"]["base"]["passed"] == 3
    with pytest.raises(ValueError):
        balanced(rows[:-1])


def test_reversal_interaction_pairs_both_checkpoints_by_manual(monkeypatch):
    cases = format_eval.locked_items()[:2]
    monkeypatch.setattr(format_eval, "locked_items", lambda: cases)
    first, second = [], []
    for arm in format_eval.ARMS:

        def describe(it, name=arm):
            return format_eval.manual(it, name)

        first.extend(sample(arm, cases, describe, lambda i, s, name=arm: name == "table"))
        second.extend(sample(arm, cases, describe, lambda i, s: i == 0 or s == 0))
    result = interaction(first, second)
    effect = result["change_in_reversal_effect"]
    assert effect["table"]["interval_95"] == [1.0, 1.0]
    assert effect["table"]["problems_up"] == 2
    assert effect["sentences"]["delta"] == 0
    assert result["models"]["lookup"]["arms"]["table"]["passed"] == 4
    assert interaction(second, first)["change_in_reversal_effect"]["table"]["delta"] == -1
    second[0]["request_seed"] = 9
    with pytest.raises(ValueError):
        interaction(first, second)


def test_weight_check_includes_missing_edits_and_rejects_a_swapped_file(tmp_path, monkeypatch):
    cases = format_eval.locked_items()[:1]
    monkeypatch.setattr(format_eval, "locked_items", lambda: cases)
    item = cases[0]
    correct, reverse = joint_order.references(item)
    rows = []
    for arm in format_eval.ARMS:
        samples = sample(arm, cases, lambda it, k=arm: format_eval.manual(it, k), lambda i, s: False)
        for row in samples:
            row.update(error="failed", score=0.0)
        rows.extend(samples)
    target = tmp_path / "table" / "seed0" / "edits" / f"{item.item_id}.npz"
    target.parent.mkdir(parents=True)
    rows[0].update(error=None, score=1.0)
    (tmp_path / "trials.jsonl").write_bytes(encode(rows))
    with pytest.raises(ValueError, match="disagree"):
        order(tmp_path)
    np.savez(target, **correct)
    index = tmp_path / "arrays.jsonl"
    report = order(tmp_path, index)
    (record,) = read_rows(index)
    assert record["npz_sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
    assert record["matches"]["all_weights"] == "original"
    with pytest.raises(FileExistsError):
        order(tmp_path, index)
    assert report["table"]["all_weights"]["original"] == 1
    assert report["table"]["missing"] == 2
    assert report["sentences"]["missing"] == 3
    np.savez(target, **reverse)
    with pytest.raises(ValueError, match="reproduce"):
        order(tmp_path)
