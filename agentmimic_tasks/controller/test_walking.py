"""G1 walking checks. Set UNITREE_RL_GYM to the checkout in LICENSE.txt to run the physics tests."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
import walking  # noqa: E402

ITEMS = walking.surgery_hw.generate(1000, 16)
DIRECT, LINKAGE = ITEMS[2], ITEMS[15]


@pytest.fixture(scope="module")
def scene():
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM to run the G1 physics tests")
    return Path(root) / "resources/robots/g1_description/scene.xml"


def test_trial_needs_both_distance_and_balance():
    poses = np.zeros((500, 3))
    poses[:, 0] = 5.0
    poses[29, 0] = 1.5
    # Starting at x=0.5 gives exactly 90% of the matched stock distance.
    assert walking._outcome(poses, None, 5.0, 0.5)["walked"]
    assert walking._outcome(poses, None, 5.0, 0.51)["status"] == "short"
    fall = walking._outcome(poses, 0.6, 5.0, 0.5)
    assert fall["status"] == "fell" and fall["distance"] == 1.0
    assert not walking._outcome(poses, 10.0, 5.0, 0.5)["walked"]


def test_manifest_rejects_duplicates_changes_and_synthetic_cases(tmp_path):
    path = tmp_path / "items.jsonl"
    item = DIRECT.to_dict()
    for rows in (
        [item, item],
        [item, {**item, "item_id": LINKAGE.item_id}],
        [{**item, "network_seed": -1}],
        [next(i.to_dict() for i in ITEMS if i.network != "g1")],
    ):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with pytest.raises(ValueError):
            walking.load_items(path)


def test_malformed_weight_files(tmp_path):
    path = tmp_path / "edit.npz"
    expected = {"w": np.zeros(2)}
    for value in (np.zeros(3), [1, np.inf], [np.nan, 0], np.array([None, None])):
        np.savez(path, w=value)
        with pytest.raises(ValueError):
            walking._load_edit(path, expected)
    with path.open("wb") as file:
        np.save(file, expected["w"])
    with pytest.raises(ValueError):
        walking._load_edit(path, expected)


def test_every_seed_with_controls_and_failed_edits(scene, tmp_path, monkeypatch):
    # Use the known exact solution in one arm and missing or corrupt archives in the other.
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(DIRECT.to_dict()) + "\n")
    out = tmp_path / "rows.jsonl"
    for arm in walking.ARMS:
        for seed in walking.SEEDS:
            folder = tmp_path / arm / f"seed{seed}"
            folder.mkdir(parents=True)
            if arm == "trained":
                edit = walking.surgery_hw.reference_edit(DIRECT.weights(), DIRECT)
                np.savez(folder / f"{DIRECT.item_id}.npz", **edit)
            elif seed == 1:
                (folder / f"{DIRECT.item_id}.npz").write_bytes(b"invalid")
    args = ["walk", "--items", str(items), "--weights", str(tmp_path), "--scene", str(scene), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", args)
    walking.main()
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["seed"] for r in rows] == [0, 1, 2]
    assert [r["runs"]["base"]["status"] for r in rows] == ["missing", "invalid", "missing"]
    for row in rows:
        runs = row["runs"]
        assert runs["stock"]["walked"] and runs["reference"]["walked"]
        assert runs["trained"]["walked"] and runs["trained"]["score"] > 0.999
        assert not runs["base"]["walked"]
    with pytest.raises(FileExistsError):
        walking.main()


def test_recording_linkage_landing_does_not_change_outcomes(scene, tmp_path):
    model = walking.load_scene(scene)
    poses = {}
    plain = walking.walk_case(model, LINKAGE, tmp_path, 0)
    filmed = walking.walk_case(model, LINKAGE, tmp_path, 0, poses)
    assert plain == filmed
    assert filmed["runs"]["stock"]["distance"] == pytest.approx(4.5239, abs=0.001)
    assert len(poses["rewired"]) * walking.CONTROL_DT > filmed["runs"]["rewired"]["fell_at"]


@pytest.mark.parametrize("value", [np.nan, 1e12])
def test_unsafe_targets_never_reach_simulator(scene, value):
    with pytest.raises(FloatingPointError):
        walking.rollout_controller(
            walking.load_scene(scene),
            DIRECT.weights(),
            lambda *_: np.zeros(47),
            lambda _: np.full(12, value),
            seconds=0.02,
        )
