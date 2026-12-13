"""Unscored development examples and an artificial identity map. No primary manuals or generated programs."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import learned_history as history
import numpy as np
import pytest
import surgery_hw as hw
from prompt_variants import question
from transfer import RUN_SEEDS, compare, encode, read_rows


@pytest.fixture(scope="module")
def manuals():
    candidates = hw.generate(32101, 40)
    linked = next(it for it in candidates if it.recipe == "g1_real:linkage")
    direct = next(it for it in candidates if it.recipe == "g1_real:direct")
    # In this synthetic manual, the old units and order actually are right.
    n = len(direct.target.joints)
    target = replace(
        direct.target,
        coupling=tuple(map(tuple, np.eye(n))),
        gear=(1.0,) * n,
        action_deg=(float(np.degrees(0.25)),) * n,
    )
    return [linked, replace(direct, item_id="identity", target=target)]


def test_only_history_changes_and_neither_input_is_mutated(manuals):
    item = manuals[0]
    stock = item.weights()
    edited = hw.reference_edit(stock, item)
    key = hw.input_key(stock)
    edited[key][:, 0] += 0.005
    edited[hw.output_prefix(stock) + ".bias"] += 0.07
    before = {k: a.copy() for k, a in edited.items()}
    partial = history.forget_units(stock, edited, item)
    expected = before[key].copy()
    expected[:, item.target.slices()["last_action"]] = stock[key][:, item.source.slices()["last_action"]]
    assert not np.array_equal(expected, before[key])
    fresh = item.weights()
    for k in before:
        np.testing.assert_array_equal(stock[k], fresh[k])
        np.testing.assert_array_equal(edited[k], before[k])
        np.testing.assert_array_equal(partial[k], expected if k == key else before[k])
    assert history.first_action_gap(item, edited, partial) == 0
    perturbed = {**partial, hw.output_prefix(stock) + ".bias": np.zeros(len(item.target.joints))}
    assert history.first_action_gap(item, edited, perturbed) > 1e-8


@pytest.fixture
def trial(manuals, tmp_path, monkeypatch):
    monkeypatch.setattr(history, "problems", lambda seed: manuals)
    root = tmp_path / "trial"
    root.mkdir()
    (root / "items.jsonl").write_bytes(encode([item.to_dict() for item in manuals]))
    models = {"base": "model-a", "trained": "model-b"}
    for arm, model in models.items():
        for seed in RUN_SEEDS:
            batch = Path(arm) / f"seed{seed}"
            folder = root / "weights" / batch
            folder.mkdir(parents=True)
            (root / batch).mkdir(parents=True)
            rows = []
            for i, item in enumerate(manuals):
                stock = item.weights()
                edit = hw.reference_edit(stock, item)
                if seed == 1:
                    edit[hw.input_key(stock)][:, item.target.slices()["last_action"]] = 0
                    if i == 0:
                        edit[hw.output_prefix(stock) + ".bias"] += 2.0
                if seed == 2 and (arm == "base" or i == 0):
                    score, error = 0.0, "private error"
                else:
                    np.savez(folder / f"{item.item_id}.npz", **edit)
                    score, error = item.score(edit, stock)
                rows.append(
                    {
                        "item_id": item.item_id,
                        "recipe": item.recipe,
                        "model": model,
                        "seed": seed,
                        "request_seed": seed * 1_000_003 + i,
                        "prompt_sha256": hashlib.sha256(question(item).encode()).hexdigest(),
                        "content": "private text",
                        "finish_reason": "stop",
                        "completion_tokens": 16,
                        "score": score,
                        "error": error,
                    }
                )
            (root / batch / "answers.jsonl").write_bytes(encode(rows))
    paired = compare(root, manuals, expected_models=models)
    (root / "paired.json").write_text(json.dumps(paired))
    return root


def test_two_arms_all_transitions_and_originals_preserved(trial, tmp_path):
    original = {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    out = tmp_path / "new"
    history.main(["--trial", str(trial), "--out", str(out)])
    rows = read_rows(out / "trials.jsonl")
    report = json.loads((out / "summary.json").read_text())
    assert len(rows) == 12
    assert "private" not in str(rows) + str(report)
    assert [r["outcome"] for r in rows[:6]] == [
        "pass_to_fail",
        "retained_pass",
        "retained_failure",
        "fail_to_pass",
        "invalid",
        "invalid",
    ]
    assert rows[4]["ablated_score"] is None and rows[4]["first_gap_rad"] is None
    assert rows[0]["answer_sha256"] == hashlib.sha256(b"private text").hexdigest()
    first = trial / "weights/base/seed0" / (rows[0]["item_id"] + ".npz")
    assert rows[0]["array_sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    assert rows[0]["first_gap_rad"] == 0 and rows[0]["original_score"] > 0.999 > rows[0]["ablated_score"]
    assert rows[3]["original_score"] < 0.999 < rows[3]["ablated_score"]
    for arm, passed in (("base", 2), ("trained", 3)):
        result = report[arm]
        assert result["answers"] == 6 and result["invalid"] == 4 - passed
        assert result["pass_to_fail"] == result["fail_to_pass"] == result["retained_failure"] == 1
        assert result["retained_pass"] == passed - 1
        assert result["original_passes"] == result["ablated_passes"] == passed
        assert result["original_rate"] == result["ablated_rate"] == passed / 6
        assert result["lost_fraction_of_passes"] == 1 / passed
        assert result["per_seed"][2]["max_first_gap_rad"] == (None if arm == "base" else 0)
        assert result["per_seed"][1]["lost_fraction_of_passes"] is None
        assert result["paired_change"]["delta"] == 0
        assert result["paired_change"]["interval_95"] == pytest.approx([-1 / 3, 1 / 3])
    assert original == {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        history.run(trial, out)
    with pytest.raises(ValueError, match="outside"):
        history.run(trial, trial / "new")


@pytest.mark.parametrize("change", ["manifest", "seed", "missing", "extra", "mismatch", "paired", "per_seed"])
def test_incomplete_or_inconsistent_evidence_never_produces_a_report(trial, tmp_path, change):
    batch = Path("base/seed0")
    path = trial / batch / "answers.jsonl"
    answers = read_rows(path)
    archive = trial / "weights" / batch / (answers[0]["item_id"] + ".npz")
    if change == "manifest":
        items = read_rows(trial / "items.jsonl")
        items[0]["content_hash"] = "0" * 64
        (trial / "items.jsonl").write_bytes(encode(items))
    if change == "seed":
        answers[0]["seed"] = 2
    if change == "missing":
        archive.unlink()
    if change == "extra":
        (archive.parent / "stale.npz").write_bytes(archive.read_bytes())
    if change == "mismatch":
        answers[0]["score"] -= 2e-7
    if change in {"paired", "per_seed"}:
        paired = json.loads((trial / "paired.json").read_text())
        target = paired["base"] if change == "paired" else paired["base"]["per_seed"][0]
        target["passed"] += 1
        (trial / "paired.json").write_text(json.dumps(paired))
    path.write_bytes(encode(answers))
    out = tmp_path / "new"
    with pytest.raises(ValueError):
        history.run(trial, out)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["nonfinite", "object", "wrong_shape"])
def test_malformed_array_is_rejected(manuals, tmp_path, kind):
    item = manuals[0]
    edits = hw.reference_edit(item.weights(), item)
    key = hw.input_key(edits)
    if kind == "nonfinite":
        edits[key][:] = np.nan
    elif kind == "object":
        edits[key] = np.array([object()])
    else:
        edits[key] = np.ones(1)
    path = tmp_path / "bad.npz"
    np.savez(path, **edits)
    with pytest.raises(ValueError):
        history.replay(item, path, 0.0)


def test_score_tolerance_does_not_mask_a_threshold_crossing(manuals, tmp_path, monkeypatch):
    item = manuals[0]
    path = tmp_path / "close.npz"
    np.savez(path, **hw.reference_edit(item.weights(), item))
    monkeypatch.setattr(hw.HwItem, "score", lambda self, edited, stock: (0.99900001, None))
    with pytest.raises(ValueError, match="original score"):
        history.replay(item, path, 0.999)
    assert history.replay(item, path, 0.99900002)["outcome"] == "retained_pass"


def test_changed_initial_command_stops_replay(manuals, tmp_path, monkeypatch):
    item = manuals[0]
    path = tmp_path / "edit.npz"
    np.savez(path, **hw.reference_edit(item.weights(), item))
    monkeypatch.setattr(history, "first_action_gap", lambda *args: 1e-12)
    with pytest.raises(ValueError, match="first command"):
        history.replay(item, path, 1.0)
