"""Numerical checks using a development G1 manual and no generated programs."""

import hashlib
import json

import joint_order as jo
import numpy as np
import pytest
import surgery_hw as hw
from prompt_variants import question
from transfer import encode, read_rows

ITEM = hw.generate(1000, 3)[2]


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
    archive.rename(archive.with_name("unexpected.npz"))
    with pytest.raises(ValueError, match="archive set"):
        jo.main([*args[:-1], str(tmp_path / "bad")])
