"""Only new measurements may support a second decision."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from response_model import Dynamics

pytest.importorskip("mujoco")
import confirmation as exp  # noqa: E402


def model():
    return Dynamics(np.vstack([np.eye(12), np.zeros((13, 12))]), np.eye(12), np.full(12, 0.1))


def test_four_new_intervals_and_a_full_tick_before_action():
    samples = np.zeros((14, 3, 12))
    samples[:, 2, 4] = 1
    samples[1:, 1, 4] = -1
    calls, attempts = exp.decisions(model(), samples)
    ankle = "motor left_ankle_pitch"
    assert calls == {"immediate": (4, ankle), "wait": (9, ankle), "confirm": (9, ankle)}
    assert attempts[0]["support"] == pytest.approx(4 * (6.5 * np.log(5) - 0.1))
    short, _ = exp.decisions(model(), samples[:8])
    assert short == {"immediate": (4, ankle), "wait": None, "confirm": None}
    samples[9:] = 0
    assert exp.decisions(model(), samples)[0] == calls


def test_rejection_erases_the_old_alarm_but_monitoring_resumes():
    samples = np.zeros((24, 3, 12))
    samples[:9, 2, 4] = 1
    samples[1:5, 1, 4] = -1
    samples[5:10, 1, 4] = 1
    samples[11:, 2, 3] = 1
    samples[12:, 1, 3] = -1
    calls, attempts = exp.decisions(model(), samples)
    assert attempts[0]["support"] < 0 < attempts[1]["support"]
    assert calls["immediate"] == (4, "motor left_ankle_pitch")
    assert calls["confirm"] == (20, "motor left_knee")


def test_sensor_calls_and_quiet_walks_are_unchanged():
    samples = np.zeros((3, 3, 12))
    assert not any(exp.decisions(model(), samples)[0].values())
    samples[:, 0, 3] = samples[:, 2, 3] = np.arange(3) / 50
    samples[:, 1, 3] = -1
    assert set(exp.decisions(model(), samples)[0].values()) == {(3, "sensor left_knee")}


def test_schedule_balances_motor_reversals_and_speeds():
    plan = list(exp.schedule())
    assert len(plan) == len(set(plan)) == 6480
    for speed in (0.25, 0.5, 0.75):
        group = [(s, fault, t) for s, v, fault, t in plan if speed == v]
        assert sum(fault == "healthy" for _, fault, _ in group) == 1800
        cases = [(fault, t) for _, fault, t in group if fault != "healthy"]
        assert set(Counter(t for _, t in cases).values()) == {3}
        assert Counter(f for f, _ in cases) == {f"motor {j}": 30 for j in exp.NAMES}
    assert all(len({(f, t) for seed, _, f, t in plan if seed == s}) == 2 for s in [plan[0][0], plan[12][0]])


def test_recorded_failures_and_matching_physics():
    if not os.getenv("SCENE"):
        pytest.skip("requires the pinned Unitree scene")
    scene, weights, dynamics = exp.setup(Path(os.environ["SCENE"]))
    case = exp.trial(scene, weights, dynamics, 982049, 0.25, "healthy", 251)
    assert case["unchanged"]["fell_at"] is None
    assert case["immediate"]["applied"] == 27
    assert case["immediate"]["fell_at"] == 1.68
    assert case["wait"]["fell_at"] == 2.12
    assert case["confirm"]["applied"] is None

    fault = exp.trial(scene, weights, dynamics, 881037, 0.5, "motor left_ankle_pitch", 43)
    assert fault["unchanged"]["fell_at"] == 2.84
    assert fault["immediate"]["applied"] == 49
    assert fault["immediate"]["fell_at"] is None
    assert fault["wait"]["applied"] == 54
