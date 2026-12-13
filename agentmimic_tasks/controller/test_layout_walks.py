"""Check fixed-start replays with synthetic development arrays only."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
import layout_walks as lw  # noqa: E402

ITEM = lw.walking.surgery_hw.generate(1000, 3)[2]


def test_unusable_answer_cannot_launch_or_count_as_a_fall():
    run = lw.attempt(None, ITEM, {"arm": "table", "seed": 0, "error": "failed", "score": 0.0}, None, None, 0.0)
    assert not run["walked"] and run["status"] == "no_launch"
    assert run["distance"] is run["fell_at"] is run["upright_s"] is None
    runs = [run, {"walked": False, "status": "fell", "fell_at": 0.38}, {"walked": True, "status": "walked"}]
    counts = lw.counts(runs)
    assert counts["launched"] == 2 and counts["walked"] == 1 and counts["fell"] == 1
    assert counts["walk_rate"] == 1 / 3 and counts["conditional_walk_rate"] == 0.5
    assert lw.counts([run])["conditional_walk_rate"] is None


def test_archive_index_rejects_missing_extra_and_mispaired_rows(tmp_path):
    trial = {"arm": "table", "seed": 0, "item_id": ITEM.item_id, "score": 0.0, "error": None}
    record = {k: v for k, v in trial.items() if k != "error"}
    path = lw.archive(tmp_path, trial)
    path.parent.mkdir(parents=True)
    path.touch()
    lw.check_index(tmp_path, [trial], [record])
    with pytest.raises(ValueError, match="index"):
        lw.check_index(tmp_path, [trial], [{**record, "seed": 1}])
    with pytest.raises(ValueError, match="archives"):
        lw.check_index(tmp_path, [{**trial, "error": "failed"}], [])
    path.unlink()
    with pytest.raises(ValueError, match="archives"):
        lw.check_index(tmp_path, [trial], [record])


def test_command_threshold_and_walking_are_separate_matched_outcomes():
    rows = [
        {
            "arm": arm,
            "seed": s,
            "item_id": ITEM.item_id,
            "score": score,
            "status": status,
            "walked": status == "walked",
            "all_weights": "neither",
        }
        for s, (score, status) in enumerate(((1.0, "short"), (0.999, "walked"), (0.9991, "walked")))
        for arm in lw.study.ARMS
    ]
    summary = lw.summarize(rows, [], [ITEM])
    table = summary["arms"]["table"]
    assert table["walked"] == table["command_passed"] == 2
    assert table["passed_but_did_not_walk"] == table["walked_but_did_not_pass"] == 1
    assert summary["walk_rate_changes"]["reverse_in_table"]["delta"] == 0
    with pytest.raises(ValueError, match="physical starts"):
        lw.summarize(rows[::-1], [], [ITEM])


def test_sanity_check_archive_and_recorded_matches(tmp_path):
    good, other = lw.joint_order.references(ITEM)
    path = tmp_path / "array.npz"
    np.savez(path, **good)
    meta = {
        "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "matches": lw.joint_order.matches(good, good, other),
        "score": 1.0,
        "replayed_score": 1.0,
    }
    for key, value in (("npz_sha256", "0" * 64), ("matches", {}), ("score", 0.999), ("replayed_score", 0.2)):
        with pytest.raises(ValueError):
            lw.checked_edit(ITEM, path, {**meta, key: value})


def test_measured_pose_and_score_match_unchanged_control_path(tmp_path):
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM to run the G1 physics test")
    model = lw.walking.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    refs = lw.joint_order.references(ITEM)
    trial = {"item_id": ITEM.item_id, "arm": "table", "seed": 2, "score": 1.0, "error": None}
    path = lw.archive(tmp_path, trial)
    path.parent.mkdir(parents=True)
    np.savez(path, **refs[0])
    meta = {
        "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "matches": lw.joint_order.matches(refs[0], *refs),
        "score": 1.0,
        "replayed_score": 1.0,
    }
    controls = lw.walking.walk_case(model, ITEM, tmp_path, 2)["runs"]
    run = lw.attempt(model, ITEM, trial, meta, tmp_path, controls["stock"]["distance"])
    assert all(run[k] == v for k, v in controls["reference"].items())
    assert run["all_weights"] == "original" and run["replayed_score"] > 0.999
