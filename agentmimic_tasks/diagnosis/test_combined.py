"""Unannounced interface sign reversals on top of a controller edit."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
import combined  # noqa: E402
import monitor_eval as protocol  # noqa: E402


def test_balanced_assignment_preserves_every_model_attempt():
    ids = [str(i) for i in range(60)]
    rows = combined.schedule(ids)
    assert len(rows) == 540
    for sample in range(3):
        selected = [r for r in rows if r["sample"] == sample]
        for kind in ("motor", "sensor", "healthy"):
            group = [r for r in selected if r["label"].split()[0] == kind]
            assert [r["item_id"] for r in group] == ids
            assert [r["seed"] for r in group] == list(range(912000 + 60 * sample, 912060 + 60 * sample))
            if kind != "healthy":
                assert all(40 <= r["onset"] < 160 for r in group)
                assert Counter(r["label"] for r in group) == {f"{kind} {name}": 5 for name in combined.NAMES}


def test_invalid_or_missing_are_never_falls_or_successes():
    pair = combined.failed("missing")
    assert combined.counts([pair], "monitor") == {"missing": 1, "walked": 0, "total": 1}
    assert combined.transition([pair]) == {"gained": 0, "lost": 0, "prevented": 0, "induced": 0}


@pytest.mark.parametrize("label", ["motor left_knee", "sensor right_hip_yaw", "healthy"])
def test_analytical_edit_has_the_same_measurements_as_stock(label):
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("requires the pinned G1 scene")
    model = combined.walking.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    item = next(i for i in combined.hw.generate(32101, 100) if i.network == "g1")
    seed, onset = 7001, 63
    original = item.weights()
    edited = combined.hw.reference_edit(original, item)
    outcome, states = combined.walk(model, edited, item.target, seed, onset, label, None)
    expected, _, stock = protocol.walk(model, original, seed, onset, label, None)
    assert outcome["fell_at"] == expected["fell_at"]
    assert outcome["distance"] == pytest.approx(expected["distance"], abs=1e-6)
    np.testing.assert_allclose(states[:, :-12], stock[:, :-12], atol=1e-6)


def test_one_missing_model_answer_loses_three_opportunities_in_one_manual():
    rows = combined.schedule([str(i) for i in range(60)])
    for row in rows:
        row["runs"] = {arm: combined.failed("walked") for arm in combined.SYSTEMS}
        if row["sample"] == 0 and row["item_id"] == "1":
            row["runs"]["base"] = combined.failed("missing")
    report = combined.summarize(rows)
    assert report["base"]["all"]["monitor"] == {"walked": 537, "missing": 3, "total": 540}
    assert report["trained_vs_base"]["delta"] == pytest.approx(3 / 540)
    assert report["trained_vs_base"]["problems_up"] == 1
    assert report["monitor_effect"]["delta"] == 0


def test_absent_controller_and_inconsistent_archive_are_distinct(tmp_path):
    item = next(i for i in combined.hw.generate(32101, 100) if i.network == "g1")
    answers = {(arm, 0, item.item_id): {"error": "no code"} for arm in combined.ARMS}
    assert combined.read_edits(tmp_path, item, 0, answers)["base"] == "missing"
    answers["base", 0, item.item_id] = {"error": None, "score": 1}
    with pytest.raises(ValueError, match="missing saved weights"):
        combined.read_edits(tmp_path, item, 0, answers)
    folder = tmp_path / "weights" / "base" / "seed0"
    folder.mkdir(parents=True)
    np.savez(folder / f"{item.item_id}.npz", invalid=np.eye(1))
    assert combined.read_edits(tmp_path, item, 0, answers)["base"] == "invalid"
