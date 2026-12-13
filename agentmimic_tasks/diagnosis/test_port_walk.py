"""Persistent raw hardware faults, using only analytical controllers from the development draw."""

import os
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
import port_walk as plant  # noqa: E402

# isort: split
# The plant adds the controller directory to the import path.
import g1_sim  # noqa: E402
import walking  # noqa: E402
from walking import surgery_hw as hw  # noqa: E402


@pytest.fixture(scope="module")
def item():
    return next(it for it in hw.generate(32101, 100) if it.recipe == "g1_real:linkage")


@pytest.fixture(scope="module")
def robot(item):
    return item.target


@pytest.fixture(scope="module")
def scene():
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("requires the pinned G1 scene")
    return walking.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")


@pytest.fixture(scope="module")
def weights(item):
    return hw.reference_edit(item.weights(), item)


def test_matching_signs_restore_the_entire_walk(scene, robot, weights):
    raw, actions = [], []
    observe = walking.hardware_observer(robot)

    def read(data, last, t):
        raw.append(observe(data, last, t))
        return raw[-1]

    def write(request):
        actions.append(request.copy())
        return hw.targets_hw(robot, request)

    expected = walking.rollout_controller(scene, weights, read, write, seconds=5, seed=21)
    assert expected["fell_at"] is None
    for label in ("healthy", "motor 1", f"sensor {robot.slices()['motor_vel'].start + 3}"):
        frames = []
        run, x, u = plant.record(scene, weights, robot, 21, label, label, frames=frames)
        assert run == {**expected, "push_ticks": 0} and len(frames) == 250
        np.testing.assert_array_equal(x, raw)
        np.testing.assert_array_equal(u, actions)


def test_recorded_stream_is_exactly_what_the_policy_saw_and_requested(scene, robot, weights, monkeypatch):
    clean, received, requested, sent = [], [], [], []
    sense, forward, targets = hw.observe_hw, g1_sim.forward, hw.targets_hw

    def capture_input(*args):
        raw = sense(*args)
        clean.append(raw.copy())
        return raw

    def capture_policy(w, x, state):
        received.append(x[0].copy())
        result = forward(w, x, state)
        requested.append(result[0][0].copy())
        return result

    def capture_motor(body, action):
        sent.append(action.copy())
        return targets(body, action)

    monkeypatch.setattr(hw, "observe_hw", capture_input)
    monkeypatch.setattr(g1_sim, "forward", capture_policy)
    monkeypatch.setattr(hw, "targets_hw", capture_motor)
    blocks = robot.slices()
    for fault, fix, channel in (
        (f"sensor {blocks['motor_vel'].start}", "healthy", blocks["motor_vel"].start),
        ("motor 1", f"sensor {blocks['battery'].start}", blocks["battery"].start),
    ):
        for values in (clean, received, requested, sent):
            values.clear()
        run, x, u = plant.record(scene, weights, robot, 21, fault, fix)
        assert len(x) == len(u) == round((run["fell_at"] or 5) * 50)
        np.testing.assert_array_equal(received, x)
        np.testing.assert_array_equal(requested, u)
        expected = np.array(clean)
        assert expected[0, channel] != 0
        expected[:, channel] *= -1
        np.testing.assert_array_equal(x, expected)
        np.testing.assert_array_equal(x[1:, blocks["last_action"]], u[:-1])
        outgoing = u.copy()
        if fault == "motor 1":
            outgoing[:, 1] *= -1
            delta = targets(robot, outgoing[0]) - targets(robot, u[0])
            assert np.count_nonzero(np.abs(delta) > 1e-10) == 2
        np.testing.assert_array_equal(outgoing, sent)
        assert x.flags.owndata and u.flags.owndata and not np.shares_memory(x, u)


@pytest.mark.parametrize(("push", "stop"), [(0, 0), (-0.4, 230), (0.4, 0)])
def test_push_counts_completed_intervals_and_stops_at_first_fall(scene, robot, weights, monkeypatch, push, stop):
    step = mujoco.mj_step
    pelvis = scene.body("pelvis").id
    forces = []

    def tracked(model, data):
        y = data.xfrc_applied[pelvis, 1]
        assert np.count_nonzero(data.xfrc_applied) == int(y != 0)
        forces.append(y)
        step(model, data)
        if len(forces) == stop:
            data.qpos[2] = 0.49

    monkeypatch.setattr(mujoco, "mj_step", tracked)
    frames = []
    run, x, u = plant.record(scene, weights, robot, 21, "healthy", push=push, frames=frames)
    expected = np.zeros(len(forces))
    expected[200:250] = push * mujoco.mj_getTotalmass(scene) / 0.1
    np.testing.assert_array_equal(forces, expected)
    assert run["push_ticks"] == np.count_nonzero(expected) // 10
    assert len(x) == len(u) == len(frames) == len(forces) // 10
    if stop:
        assert run["fell_at"] == 0.46 and len(x) == 23 and run["push_ticks"] == 3


def test_only_fault_sensors_are_restricted_to_velocity_channels(robot):
    for fault, fix in [
        ("motor -1", "healthy"),
        ("motor 12", "healthy"),
        ("sensor 0", "healthy"),
        ("healthy", f"sensor {hw.obs_size(robot)}"),
        ("joint 0", "healthy"),
    ]:
        with pytest.raises(ValueError):
            plant.record(None, {}, robot, 0, fault, fix)


@pytest.mark.parametrize(("kind", "ticks"), [("motor", 10), ("sensor", 25)])
def test_delayed_compensation_keeps_the_decision_prefix(scene, robot, weights, monkeypatch, kind, ticks):
    index = 1 if kind == "motor" else robot.slices()["motor_vel"].start + 1
    label = f"{kind} {index}"
    _, x, u = plant.record(scene, weights, robot, 21, label, push=-0.4)
    measured, sent = [], []
    observe, command = hw.observe_hw, hw.targets_hw

    def read(*args):
        value = observe(*args)
        measured.append(value.copy())
        return value

    def write(body, action):
        sent.append(action.copy())
        return command(body, action)

    monkeypatch.setattr(hw, "observe_hw", read)
    monkeypatch.setattr(hw, "targets_hw", write)
    _, data, requests = plant.record(scene, weights, robot, 21, label, label, push=-0.4, after=ticks)
    assert len(data) > ticks
    np.testing.assert_array_equal(data[:ticks], x[:ticks])
    np.testing.assert_array_equal(requests[:ticks], u[:ticks])
    expected = np.array(sent if kind == "motor" else measured)
    assert np.all(expected[[ticks - 1, ticks], index] != 0)
    expected[:ticks, index] *= -1
    np.testing.assert_array_equal(requests if kind == "motor" else data, expected)
    np.testing.assert_array_equal(data[1:, robot.slices()["last_action"]], requests[:-1])


@pytest.mark.parametrize("after", [-1, False, 1.5])
def test_delay_uses_whole_control_ticks(robot, after):
    with pytest.raises(ValueError, match="ticks"):
        plant.record(None, {}, robot, 0, "healthy", after=after)
