import os
from collections import Counter
from pathlib import Path

import confirmation
import edge_eval
import edge_sim
import numpy as np
import pytest
import spacing


@pytest.fixture(scope="module")
def robot():
    if "SCENE" not in os.environ:
        pytest.skip("set SCENE to the pinned G1 scene")
    model = confirmation.load_scene(Path(os.environ["SCENE"]))
    with np.load(confirmation.replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as weights:
        return model, dict(weights)


@pytest.mark.parametrize("stride", [0, -1, 10, 11, 1.0, True, None])
def test_spacing_must_bracket_only_one_update(robot, stride):
    with pytest.raises(ValueError, match="spacing"):
        edge_sim.simulate(*robot, 1025000, spacing=stride)


def test_changes_only_two_sample_times(robot, monkeypatch):
    seed = 1025000
    fault = {"motor": 0, "onset": 111}
    stock, states, sensors, edges = edge_sim.simulate(*robot, seed, **fault)
    step = edge_sim.mujoco.mj_step
    raw = []

    def record(model, data):
        step(model, data)
        raw.append(data.qvel[6:].copy())

    monkeypatch.setattr(edge_sim.mujoco, "mj_step", record)
    attempt, replay, repeated, changed = edge_sim.simulate(*robot, seed, **fault, spacing=4)
    assert stock == attempt and attempt["fall"] == 188
    np.testing.assert_array_equal(states, replay)
    np.testing.assert_array_equal(sensors, repeated)
    np.testing.assert_array_equal(edges[:, (1, 3)], changed[:, (1, 3)])
    center = np.arange(9, len(raw) - 10, 10)
    np.testing.assert_array_equal(changed[:, :3], np.array(raw)[center[:, None] + [-4, 0, 4]])
    assert not np.array_equal(edges[:, 0], changed[:, 0])
    assert not np.array_equal(edges[:, 2], changed[:, 2])


def test_new_independent_schedule():
    rows = list(spacing.starts())
    old = list(edge_eval.schedule())
    assert len(rows) == len(old) == 120
    assert [s[0] for s in rows] == list(range(1377900, 1378020))
    assert Counter(s[1] for s in rows) == dict.fromkeys(range(12), 10)
    assert Counter(s[4] for s in rows) == {-1: 60, 1: 60}
    assert sorted(s[2] for s in rows) == list(range(40, 160))
    assert not {s[0] for s in rows} & {s[0] for s in old}
    assert rows == list(spacing.starts())
    assert all([s[k] for s in rows] != [s[k] for s in old] for k in range(1, 5))


@pytest.mark.parametrize("a,b,expected", [(0, 0, 1), (1, 1, 1), (3, 0, 0.25), (0, 4, 0.125), (4, 1, 0.375)])
def test_paired_binomial(a, b, expected):
    assert spacing.two_sided(a, b) == expected


def test_counts_only_matched_initial_states():
    rows = [
        {"seed": i, "edge": {"fall": 88 if i % 3 == 0 else None, "applied": 120 if i % 2 else None}}
        for i in range(120)
    ]
    wide = [
        {"seed": i, "edge": {"fall": 55 if i % 4 == 0 else None, "applied": 99 if i % 4 else None}} for i in range(120)
    ]
    results = spacing.paired(rows, wide)
    assert results["falls_at_2ms_only"] == 30
    assert results["falls_at_8ms_only"] == 20
    assert results["fall_difference"] == pytest.approx(-10 / 120)
    assert results["action_difference"] == pytest.approx(30 / 120)
    assert results["fall_difference_interval"][0] < results["fall_difference"] < results["fall_difference_interval"][1]
    assert spacing.paired(wide, rows)["p_two_sided"] == results["p_two_sided"]
    assert spacing.paired(rows, rows)["fall_difference_interval"] == [0, 0]
    for malformed in (wide[:-1], wide[::-1], [*wide[:-1], wide[0]]):
        with pytest.raises(ValueError):
            spacing.paired(rows, malformed)


def test_reading_noise_calibration(robot):
    _, weights = robot
    scene, _, low = confirmation.setup(Path(os.environ["SCENE"]))
    fits = {step: spacing.measured_models(*robot, step) for step in spacing.SPACINGS}
    for step in spacing.SPACINGS:
        assert tuple(fits[step]) == edge_eval.NOISE
        clean = fits[step][0.0]
        noisy = fits[step][0.05]
        assert np.trace(clean.precision) > np.trace(noisy.precision)
        assert not np.array_equal(clean.weights, noisy.weights)
    # Reuse a previous test case to check paired rollout. Do not open new test data.
    plan = next(edge_eval.schedule())
    rows = list(spacing.compare(scene, weights, low, fits, plan))
    assert len(rows) == 15
    assert all(row["two_sha256"] != row["eight_sha256"] for row in rows)
    prior = list(edge_eval.evaluate(scene, weights, low, fits[1], plan))
    for current, original in zip(rows, prior, strict=True):
        assert current["two"] == original["edge"]
        assert current["unchanged"] == original["unchanged"]
