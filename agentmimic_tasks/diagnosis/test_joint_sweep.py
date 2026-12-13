import os
from pathlib import Path

import confirmation
import edge_eval
import joint_sweep
import numpy as np
import pytest
import spacing
from diagnose import NAMES


def test_all_motors_both_directions():
    plans = list(joint_sweep.plans())
    assert len(plans) == 60 * 24
    assert plans == list(joint_sweep.plans())
    times = []
    for i in range(60):
        group = plans[24 * i : 24 * (i + 1)]
        assert {seed for seed, *_ in group} == {1599000 + i}
        assert len({j[2] for j in group}) == 1
        times.append(group[0][2])
        assert {(motor, side) for _, motor, _, _, side in group} == {(m, s) for m in range(12) for s in (-1, 1)}
    assert sorted(t // 2 for t in times) == list(range(20, 80))


def test_compare_motors_and_cluster_by_start():
    rows = []
    right = NAMES.index("right_hip_roll")
    for seed, motor, onset, _, side in joint_sweep.plans():

        def fake(fall):
            return {"fall": 210 if fall else None, "ok": not fall, "applied": None, "call": None, "decision": None}

        rows.append(
            {
                "seed": seed,
                "motor": motor,
                "onset": onset,
                "force": 123 * side,
                "sigma": 0.05,
                "condition": "synchronized",
                "unchanged": fake(True),
                "two": fake(motor == right and seed % 2 == 0),
                "eight": fake(False),
                "immediate": fake(False),
                "confirm": fake(False),
            }
        )
    result = joint_sweep.report(rows)
    assert result["joint"]["right_hip_roll"]["two"]["falls"] == 60
    assert result["all"]["two"]["falls"] == 60
    assert result["all"]["unchanged_falls"] == 1440
    assert result["all"]["eight"]["falls"] == 0
    effects = result["effects"]
    assert effects["all"]["mean"] == pytest.approx(0.5 / 12)
    assert effects["right_minus_others"] == effects["right_minus_left"]
    assert effects["right_minus_others"]["mean"] == 0.5
    cluster = np.random.default_rng(0).integers(0, 60, size=(10000, 60))
    interval = np.quantile((cluster % 2 == 0).mean(axis=1), (0.025, 0.975))
    assert effects["right_minus_others"]["interval"] == pytest.approx(interval)
    assert effects["all"]["interval"] == pytest.approx(interval / 12)
    for bad in (rows[:-1], rows[::-1], [rows[1], *rows[1:]], [{**rows[0], "sigma": 0.0}, *rows[1:]]):
        with pytest.raises(ValueError):
            joint_sweep.report(bad)


def test_filter_replays_existing_start():
    if "SCENE" not in os.environ:
        pytest.skip("set SCENE to the pinned G1 scene")

    scene, weights, low = confirmation.setup(Path(os.environ["SCENE"]))
    models = joint_sweep.calibrate(scene, weights)
    sample = next(edge_eval.schedule())
    original = list(spacing.compare(scene, weights, low, models, sample))
    row = joint_sweep.one(scene, weights, low, models, sample)
    assert len(original) == 5
    assert row == original[-1]
    assert row["condition"] == "synchronized"
    assert row["sigma"] == 0.05
