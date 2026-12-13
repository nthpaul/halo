"""Check the absence of faults and the consequences of deliberately false calls on long walks."""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
import endurance  # noqa: E402


class Scripted:
    def __init__(self, tick=None):
        self.tick = tick
        self.calls = 0

    def observe(self, frame):
        self.calls += 1
        if self.calls == self.tick:
            return "motor left_hip_roll"
        return None


def test_speeds_are_applied_to_the_policy_only():
    source = np.arange(47, dtype=float)
    for speed in endurance.SPEEDS:
        values = source.copy()
        endurance.set_speed(values, speed)
        assert values[6] == 2 * speed
        np.testing.assert_array_equal(np.delete(source, 6), np.delete(values, 6))


def test_false_alarm_rates_distinguish_a_late_call_from_an_induced_fall():
    healthy = {"fell_at": None, "elapsed": 60.0, "distance": 28.0}
    fell = {"fell_at": 5.8, "elapsed": 5.8, "distance": 2.0}
    rows = [
        {"before": healthy, "after": healthy, "called": None, "applied": None},
        {"before": healthy, "after": healthy, "called": 3000, "applied": None},
        {"before": healthy, "after": fell, "called": 250, "applied": 251},
        {"before": fell, "after": fell, "called": 251, "applied": 252},
    ]
    result = endurance.summary(rows)
    assert result["called"] == 3 and result["in_first_five_seconds"] == 1
    assert result["applied"] == 2 and result["induced_falls"] == 1
    assert result["baseline_falls"] == 1 and result["monitored_falls"] == 2
    assert result["exposure_seconds"] == pytest.approx(185.8)


def test_nominal_speed_matches_original_healthy_rollout():
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("requires pinned Unitree scene")
    model = endurance.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    weights = dict(np.load(endurance.replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False))
    reference, _ = endurance.replay.walk(model, weights, 7001, 51, "healthy")
    for tick in (None, 24, 250):
        solver = Scripted(tick)
        row = endurance.trial(model, weights, 7001, 0.5, solver, seconds=5)
        assert row["before"]["distance"] == reference["distance"]
        assert row["before"]["fell_at"] == reference["fell_at"]
        assert row["called"] == tick
        assert solver.calls == (tick or 250)
        assert row["applied"] == (25 if tick == 24 else None)
        assert (row["before"] == row["after"]) == (tick != 24)
