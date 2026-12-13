"""Check stock replay parity, one-based command timing and the three speed samples."""

import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
import confirmation  # noqa: E402
import edge_sim  # noqa: E402
from diagnose import NAMES  # noqa: E402


@pytest.fixture(scope="module")
def robot():
    if "SCENE" not in os.environ:
        pytest.skip("set SCENE to the pinned G1 scene")
    model = confirmation.load_scene(Path(os.environ["SCENE"]))
    with np.load(confirmation.replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as weights:
        return model, dict(weights)


def test_calibration_trace(robot):
    _, _, signals, edges = edge_sim.simulate(*robot, 36100, jitter=True)
    np.testing.assert_array_equal(signals, confirmation.calibration_walk(*robot, 36100))
    np.testing.assert_array_equal(edges[:, 3], signals[:-1, 2])


@pytest.mark.parametrize("apply", [None, 114, 119, 188])
def test_frozen_hip_reversal_and_correction_tick(robot, apply):
    fault = "motor left_hip_pitch"
    call = None if apply is None else (apply, 0)
    run, states, samples, edges = edge_sim.simulate(*robot, 1025000, motor=0, onset=111, call=call)
    original = None if apply is None else (apply - 1, fault)
    ref, history, readings = confirmation.simulate(*robot, 1025000, 0.5, fault, 111, original)
    assert run["distance"] == ref["distance"]
    assert run["applied"] == ref["applied"]
    np.testing.assert_array_equal(states, history)
    np.testing.assert_array_equal(samples, readings)
    if apply in (None, 188):
        assert run["fall"] == 188 and run["applied"] is None
    assert edges.shape == (len(samples) - 1, 4, 12)
    np.testing.assert_array_equal(edges[:, 1], samples[:-1, 1])
    np.testing.assert_array_equal(edges[:, 3], samples[:-1, 2])


def test_healthy_bump_and_false_action(robot):
    kwargs = {"bump_step": 981, "force": -128.42759999999998}
    _, nominal, _, _ = edge_sim.simulate(*robot, 1146027)
    _, base, _, _ = edge_sim.simulate(*robot, 1146027, **kwargs)
    action = (106, NAMES.index("right_ankle_roll"))
    run, acted, _, _ = edge_sim.simulate(*robot, 1146027, call=action, **kwargs)
    assert run["distance"] == pytest.approx(1.2386136996427086)
    assert (run["fall"], run["applied"], run["force_steps"]) == (146, 106, 50)
    assert not np.array_equal(nominal[98:], base[98:])
    np.testing.assert_array_equal(nominal[:98], base[:98])
    np.testing.assert_array_equal(base[:106], acted[:106])


def test_mid_interval_force_and_physics_speed_alignment(robot, monkeypatch):
    step = mujoco.mj_step
    speeds, loaded = [], []

    def record(scene, data):
        if data.xfrc_applied.any():
            loaded.append(len(speeds) + 1)
        step(scene, data)
        speeds.append(data.qvel[6:].copy())

    monkeypatch.setattr(mujoco, "mj_step", record)
    _, _, samples, edges = edge_sim.simulate(*robot, 1146027, bump_step=987, force=-64.2138)
    assert loaded == list(range(987, 1037))
    # The list starts at physics step 1. The first command straddles steps 9, 10 and 11.
    i = np.arange(9, len(speeds) - 10, 10)
    np.testing.assert_array_equal(edges[:, :3], np.array(speeds)[i[:, None] + [-1, 0, 1]])
    np.testing.assert_array_equal(edges[:, 3], samples[:-1, 2])
