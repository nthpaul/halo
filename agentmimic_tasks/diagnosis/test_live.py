"""The last measured command must precede any change on a continuous walk."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
import live  # noqa: E402

ALERT = 3


def fake_rollout(monkeypatch, falling=False):
    """Expose the velocity and command arriving at the controller and actuator each tick."""
    signals = []

    def run(model, weights, read, write, **kwargs):
        data = SimpleNamespace(
            qpos=np.r_[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, live.DEFAULT],
            qvel=np.ones(18),
        )
        for tick in range(1, 40):
            if falling and tick == ALERT + 17:
                data.qpos[2] = 0.49
            action = np.full(12, float(tick))
            obs = read(data, action, tick * 0.02)
            targets = write(action) - live.DEFAULT
            signals.append((obs[21:33], targets))
            if data.qpos[2] < 0.5:
                break
        return {"distance": 0.0, "fell_at": tick * 0.02 if falling else None, "seconds": 5.0}

    monkeypatch.setattr(live, "rollout_controller", run)
    return signals


@pytest.mark.parametrize("arm", ["rule", "known"])
@pytest.mark.parametrize("fault,channel", [("sensor left_hip_pitch", 0), ("motor left_hip_pitch", 1)])
@pytest.mark.parametrize("delay,ticks", [(0, 17), (100, 22), (300, 32)])
def test_exact_decision_and_intervention_timing(monkeypatch, arm, fault, channel, delay, ticks):
    signals = fake_rollout(monkeypatch)
    received = []

    def solver(table):
        assert table.shape == (12, 4)
        assert len(signals) == ALERT + 16 - 1  # final command computed, still uncorrected
        received.append(table)
        return fault

    monkeypatch.setattr(live, "baseline", solver)
    result, trace, states = live.walk(None, None, 41, ALERT, fault, arm, delay)
    if arm == "rule":
        assert len(received) == 1
        np.testing.assert_array_equal(received[0], live.alignment(trace))
    else:
        assert not received
    np.testing.assert_array_equal(trace[:, 2, 0], np.arange(ALERT, ALERT + 17) * live.ACTION_SCALE)
    assert len(states) == result["applied_step"] == ALERT + ticks
    for step, signal in enumerate(signals, 1):
        assert (signal[channel][0] < 0) == (ALERT <= step < ALERT + ticks)
        assert np.all(signal[1 - channel] > 0)
        assert np.all(signal[channel][1:] > 0)


def test_rule_uses_its_own_guess_even_when_wrong(monkeypatch):
    signals = fake_rollout(monkeypatch)
    monkeypatch.setattr(live, "baseline", lambda table: "motor left_hip_roll")
    live.walk(None, None, 41, ALERT, "motor left_hip_pitch", "rule", 0)
    assert np.all(signals[-1][1][:2] < 0)
    assert np.all(signals[-1][1][2:] > 0)


def test_known_label_does_not_revive_a_fallen_robot(monkeypatch):
    signals = fake_rollout(monkeypatch, falling=True)
    monkeypatch.setattr(live, "baseline", lambda table: pytest.fail("no solver in known-label control"))
    result, _, _ = live.walk(None, None, 41, ALERT, "motor left_hip_pitch", "known", 0)
    assert result["applied_step"] is None and result["fell_at"] is not None
    assert signals[-1][1][0] < 0


def test_paired_counts_include_new_falls_and_short_upright_walks():
    fall = {"fell_at": 0.4, "ok": False}
    short = {"fell_at": None, "ok": False}
    walk = {"fell_at": None, "ok": True}
    assert live.compare([fall, walk, short, walk], [short, fall, walk, walk]) == {
        "falls": 1,
        "prevented": 1,
        "new_falls": 1,
        "walks": 2,
        "restored": 1,
        "lost": 1,
    }


def test_physics_matches_frozen_restart_inputs():
    root = os.getenv("UNITREE_RL_GYM")
    if not root:
        pytest.skip("set UNITREE_RL_GYM for the MuJoCo integration test")
    model = live.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    weights = dict(np.load(live.replay.CONTROLLER / "g1_policy_weights.npz"))
    case = next(c for c in live.cases("dev") if c[0].startswith("motor "))
    _, reference = live.replay.trial(model, weights, case, None)
    row = live.trial(model, weights, case)
    live.check_reference(row, reference)
    with pytest.raises(ValueError):
        live.check_reference(row, {**reference, "guess": "inconsistent"})
