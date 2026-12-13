"""Cross-size split, replay, sample identity and paired inference."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
from build_transfer import select_answer, training_item
from mismatch import rotate
from prompt_variants import question
from surgery_harness import score_completion
from surgery_hw import generate, obs_size
from surgery_hw_prompt import render
from surgery_task import input_key
from teach_edits import build, source_items, worked_example
from transfer import ITEM_SEED, check_batch, compare, encode, paired, problems, score_batch, summarize

ITEMS = problems(ITEM_SEED, 3)


def test_training_filters_out_all_full_size_examples():
    pool = [item for seed in range(1, 5) for item in generate(seed, 100)]
    kept = [item for item in pool if training_item(item)]
    assert len(kept) == 150
    assert {len(item.source.joints) for item in kept} == {6, 10}
    assert not any(item.network == "g1" for item in kept)
    held_out = problems(ITEM_SEED)
    assert len(held_out) == 60
    assert all(it.network == "g1" and len(it.source.joints) == 12 for it in held_out)
    assert all(it.item_id not in {t.item_id for t in pool} for it in held_out)
    assert held_out == [it for it in generate(ITEM_SEED, 800) if it.network == "g1"][:60]


@pytest.mark.parametrize("seed", [-1, 1, 8, 1000, 32101, 32102])
def test_invalid_split(seed):
    with pytest.raises(ValueError):
        problems(seed)


def test_shortest_finished_verified_answer_only():
    tokenizer = SimpleNamespace(encode=lambda text, **_: SimpleNamespace(ids=text.split()))
    template = {"finish_reason": "stop", "score": 1.0, "content": "x", "error": None}
    candidates = [
        dict(template, sample=0, score=0.999),
        dict(template, sample=1, finish_reason="length"),
        dict(template, sample=2, content="three word program"),
        dict(template, sample=3, content="short program"),
    ]
    assert select_answer(candidates, tokenizer)["sample"] == 3
    with pytest.raises(ValueError):
        select_answer(candidates[1:], tokenizer)
    assert select_answer([dict(row, error="failure") for row in candidates], tokenizer) is None


def _rows(model, seed, values):
    return [
        {
            "model": model,
            "seed": seed,
            "request_seed": seed * 1_000_003 + i,
            "item_id": item.item_id,
            "recipe": item.recipe,
            "prompt_sha256": hashlib.sha256(render(item).encode()).hexdigest(),
            "content": "",
            "finish_reason": "length",
            "completion_tokens": 32000,
            "score": score,
            "error": None,
        }
        for i, (item, score) in enumerate(zip(ITEMS, values, strict=True))
    ]


def test_score_batch_does_not_drop_invalid_answers_or_let_inputs_claim_success(tmp_path):
    rows = score_batch(_rows("m", 0, [1, 1, 1]), ITEMS, 0, "m", tmp_path)
    assert summarize(rows)["errors"] == len(ITEMS)
    assert summarize(rows)["passed"] == 0
    assert not list((tmp_path / "edits").iterdir())


def test_controller_archive_contains_actual_program_result(tmp_path):
    item = ITEMS[0]
    key = input_key(item.weights())
    path = tmp_path / "edited.npz"
    code = f"""\x60\x60\x60python
import numpy as np
def edit(w):
    w['{key}'] = np.zeros((w['{key}'].shape[0],{obs_size(item.target)}))
    return w
\x60\x60\x60"""
    result = score_completion(code, item, edit_path=path)
    assert result["error"] is None and result["score"] < 0.999
    with np.load(path, allow_pickle=False) as arrays:
        assert not arrays[key].any()
        assert set(arrays) == set(item.weights())


def test_wrong_answer_order_prompt_model_or_seed_is_fatal():
    rows = _rows("m", 0, [0, 1, 1])
    for batch in (rows[:-1], rows[::-1], [rows[0]] * 3, [{**rows[0], "prompt_sha256": "old"}, *rows[1:]]):
        with pytest.raises(ValueError):
            check_batch(batch, ITEMS, 0, "m", scored=True)
    with pytest.raises(ValueError):
        check_batch(rows, ITEMS, 1, "m", scored=True)
    with pytest.raises(ValueError):
        check_batch(rows, ITEMS, 0, "another", scored=True)


def test_paired_summary_counts_items_once(tmp_path):
    for arm, values in (("base", [0.999, 0.9991, 0.0]), ("trained", [1, 1, 0])):
        for seed in range(3):
            directory = tmp_path / arm / f"seed{seed}"
            directory.mkdir(parents=True)
            (directory / "answers.jsonl").write_bytes(encode(_rows(arm, seed, values)))
    with pytest.raises(ValueError):
        compare(tmp_path, ITEMS, expected_models={"base": "trained", "trained": "base"})
    report = compare(tmp_path, ITEMS, expected_models={"base": "base", "trained": "trained"})
    assert report["base"]["passed"] == 3 and report["trained"]["passed"] == 6
    assert report["pass_rate"]["delta"] == pytest.approx(1 / 3)
    assert report["pass_rate"]["problems_up"] == 1
    assert report["pass_rate"] == paired(np.array([[1, 0, 0]]))


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_controller_is_a_recorded_failure(tmp_path, value):
    item = ITEMS[0]
    path = tmp_path / "invalid.npz"
    code = f"""\x60\x60\x60python
import numpy as np
def edit(w):
    w['lstm.weight_ih_l0'] = np.zeros((w['lstm.weight_ih_l0'].shape[0],{obs_size(item.target)}))
    w['lstm.bias_ih_l0'][0] = float('{value}')
    return w
\x60\x60\x60"""
    assert score_completion(code, item, edit_path=path) == {"score": 0.0, "error": "nonfinite weights"}
    assert not path.exists()


def test_worked_examples_are_standalone_and_small():
    train, source = build()
    assert len(train) == len(source) == 150
    assert all("right_ankle_pitch_joint" not in row["messages"][0]["content"] for row in train)
    assert len({r["prompt_sha256"] for r in source}) == len(source)
    for n in (6, 10):
        item = next(it for it in generate(1, 100) if len(it.source.joints) == n)
        result = score_completion("\x60\x60\x60python\n" + worked_example(item) + "\n\x60\x60\x60", item)
        assert result["score"] > 0.999 and result["error"] is None


def test_mismatch_preserves_shapes_and_never_reuses_same_case():
    cases = problems(ITEM_SEED)
    other = rotate(cases)
    assert {case.item_id for case in other.values()} == set(other)
    for item in cases:
        assert other[item.item_id].item_id != item.item_id
        assert obs_size(other[item.item_id].target) == obs_size(item.target)


def test_variants_preserve_the_new_question_and_all_motor_data():
    item = ITEMS[0]
    standard = render(item)
    assert question(item) == standard
    worked = question(item, "example")
    assert worked.endswith(standard) and worked.count("def edit(weights):") == 1
    notes = question(item, "notes")
    assert notes != standard and notes.count(" counts/rev, gear ") == 12
    for i, motor in enumerate(item.target.motors):
        gear, counts = item.target.gear[i], item.target.counts_per_rev[i]
        assert f"Port {i} ({motor}): {counts} counts/rev, gear {gear:g}." in notes
    homes = [row for row in standard.splitlines() if ": home " in row]
    assert len(homes) == 12 and "\n".join(reversed(homes)) in notes


def test_extra_examples_still_never_pair_ankles_or_use_the_g1():
    items = source_items(extended=True)
    assert len(items) == len({it.item_id for it in items}) == 630
    assert {len(it.source.joints) for it in items} == set(range(6, 11))
    for item in items:
        assert item.network != "g1"
        assert sum(name.endswith("_ankle_roll_joint") for name in item.target.joints) <= 1
        assert sum(sum(v != 0 for v in row) > 1 for row in item.target.coupling) <= 2
    for side in ("left", "right"):
        item = next(it for it in items[150:] if f"{side}_ankle_roll_joint" in it.source.joints)
        result = score_completion("\x60\x60\x60python\n" + worked_example(item) + "\n\x60\x60\x60", item)
        assert result["error"] is None and result["score"] > 0.999
