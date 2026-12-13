"""Numerical checks using a development G1 manual and no generated programs."""

import hashlib
import json

import joint_order as jo
import layout_challenge as layouts
import numpy as np
import pytest
import surgery_hw as hw
from prompt_variants import question
from transfer import encode, read_rows

ITEM = hw.generate(1000, 3)[2]


def test_printed_order_prediction_on_a_non_reversing_permutation():
    # Independently permute the stock network, then apply the ordinary hardware conversion.
    stock = ITEM.weights()
    joints = list(ITEM.source.joints)
    order = [*range(1, len(joints)), 0]
    inverse = np.argsort(order)
    text = layouts.manual(ITEM, "field")
    start, rest = text.split(layouts.HOME)
    rows, end = rest.split("\n\n", 1)
    by_name = {r.split(":")[0].strip(): r for r in rows.splitlines()}
    lines = [by_name[joints[i]] for i in order]
    cycled = start + layouts.HOME + "\n".join(lines) + "\n\n" + end
    for block in ("joint_pos", "joint_vel", "last_action"):
        cols = stock["lstm.weight_ih_l0"][:, ITEM.source.slices()[block]]
        cols[:] = cols[:, inverse]
    for key in ("actor.2.weight", "actor.2.bias"):
        stock[key] = stock[key][inverse]
    expected = hw.reference_edit(stock, ITEM)
    good, printed = jo.references(ITEM, jo.angle_order(ITEM, cycled))
    assert set(jo.matches(expected, good, printed, jo.MIXED_LABELS).values()) == {"printed"}
    assert set(jo.matches(good, good, printed, jo.MIXED_LABELS).values()) == {"original"}
    with pytest.raises(ValueError, match="joint"):
        jo.angle_order(ITEM, cycled.replace(lines[0], lines[-1]))


@pytest.mark.parametrize("arm", layouts.ARMS)
def test_angle_order_uses_the_rendered_manual(arm):
    order = jo.angle_order(ITEM, layouts.manual(ITEM, arm))
    ids = list(range(len(ITEM.source.joints)))
    assert sorted(order) == ids
    assert (order == ids) == (arm == "standard")
    assert (order == ids[::-1]) == (arm == "notes")
    if arm == "notes":
        expected = jo.references(ITEM)[1]
        actual = jo.references(ITEM, order)[1]
        for key in expected:
            np.testing.assert_allclose(actual[key], expected[key], atol=jo.TOL, rtol=jo.TOL)


def test_reverse_source_channels_and_require_both_actor_arrays():
    stock = ITEM.weights()
    good, reverse = jo.references(ITEM)
    # Independently permute the stock network before applying the standard conversion.
    for block in ("joint_pos", "joint_vel", "last_action"):
        s = ITEM.source.slices()[block]
        stock["lstm.weight_ih_l0"][:, s] = stock["lstm.weight_ih_l0"][:, s][:, ::-1].copy()
    for key in ("actor.2.weight", "actor.2.bias"):
        stock[key] = stock[key][::-1].copy()
    expected = hw.reference_edit(stock, ITEM)
    assert set(jo.matches(expected, good, reverse).values()) == {"reversed"}
    assert set(jo.matches(good, good, good).values()) == {"both"}
    expected["actor.2.bias"] = good["actor.2.bias"]
    assert jo.matches(expected, good, reverse) == {
        "input_bias": "reversed",
        "output": "neither",
        "all_weights": "neither",
    }


@pytest.mark.parametrize("bad", [np.zeros(1), np.full(256, np.nan), np.full(256, np.inf), np.zeros(256, dtype=int)])
def test_reject_bad_arrays(tmp_path, bad):
    path = tmp_path / "bad.npz"
    good, _ = jo.references(ITEM)
    np.savez(path, **{**good, "lstm.bias_ih_l0": bad})
    with pytest.raises(ValueError, match="invalid array"):
        jo.load(path, good)


def test_numeric_recount_and_archive_set(tmp_path, monkeypatch):
    monkeypatch.setattr(jo, "problems", lambda _: [ITEM])
    good, _ = jo.references(ITEM)
    root = tmp_path / "trial"
    root.mkdir()
    (root / "items.jsonl").write_bytes(encode([ITEM.to_dict()]))
    rows = []
    for arm in jo.ARMS:
        for s in range(3):
            folder = root / "weights" / arm / f"seed{s}"
            folder.mkdir(parents=True)
            if s == 0:
                np.savez(folder / f"{ITEM.item_id}.npz", **good)
            rows.append(
                {
                    "arm": arm,
                    "seed": s,
                    "item_id": ITEM.item_id,
                    "recipe": ITEM.recipe,
                    "request_seed": s * 1_000_003,
                    "finish_reason": "stop",
                    "completion_tokens": 1,
                    "score": float(s == 0),
                    "error": None if s == 0 else "failed",
                    "answer_sha256": "0" * 64,
                }
            )
    for group, variant in (("primary", "standard"), ("notes", "notes")):
        digest = hashlib.sha256(question(ITEM, variant).encode()).hexdigest()
        (tmp_path / f"{group}.jsonl").write_bytes(encode([{**r, "prompt_sha256": digest} for r in rows]))
    out = tmp_path / "out"
    args = ["--primary", str(root), "--notes", str(root), "--logs", str(tmp_path), "--out", str(out)]
    jo.main(args)
    values = read_rows(out / "records.jsonl")
    assert len(values) == 12 and values[0]["matches"]["output"] == "original" and values[1]["matches"] is None
    result = json.loads((out / "summary.json").read_text())["notes"]["trained"]
    assert result["usable"] == 1 and result["missing"] == 2 and result["all_weights"]["original"] == 1
    archive = root / "weights/base/seed0" / f"{ITEM.item_id}.npz"
    assert values[0]["npz_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setattr(layouts, "locked_items", lambda: [ITEM])
    monkeypatch.setattr(layouts, "_assignments", lambda _: {ITEM.item_id: "field"})
    digest = hashlib.sha256(question(ITEM, "mixed").encode()).hexdigest()
    logs = tmp_path / "balanced"
    logs.mkdir()
    (logs / "primary.jsonl").write_bytes(encode([{**r, "prompt_sha256": digest} for r in rows]))
    mixed = tmp_path / "mixed"
    jo.main(["--mixed", str(root), "--logs", str(logs), "--out", str(mixed)])
    report = json.loads((mixed / "summary.json").read_bytes())
    for arm in jo.ARMS:
        block = report[layouts.presentation(ITEM.item_id)][arm]
        assert (block["attempts"], block["usable"], block["missing"]) == (3, 1, 2)
        assert block["all_weights"]["both"] + block["all_weights"]["original"] == 1
    with pytest.raises(SystemExit):
        jo.main([*args, "--mixed", str(root)])
    archive.rename(archive.with_name("unexpected.npz"))
    with pytest.raises(ValueError, match="archive set"):
        jo.main([*args[:-1], str(tmp_path / "bad")])
