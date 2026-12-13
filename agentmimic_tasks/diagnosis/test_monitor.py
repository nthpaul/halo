"""The monitor receives signal arrays alone and can intervene only after a complete diagnosis."""

import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
import monitor  # noqa: E402
import monitor_eval as experiment  # noqa: E402


def test_reversed_sensor_needs_17_samples_and_seven_more_matching_windows():
    solver = monitor.Monitor()
    velocity = np.ones(12)
    velocity[4] = -1
    for step in range(1, 25):
        position = np.full(12, float(step))
        verdict = solver.observe(np.stack((position, velocity, position + 2)))
        assert verdict == ("sensor left_ankle_pitch" if step == 24 else None)


def test_persistence_resets_on_health_or_a_change_of_joint(monkeypatch):
    a, b = "motor left_knee", "motor right_knee"
    calls = iter([a] * 7 + [monitor.HEALTHY] + [a] * 7 + [b] * 8)
    monkeypatch.setattr(monitor, "baseline", lambda table: next(calls))
    solver = monitor.Monitor()
    # Sixteen incomplete windows and twenty-two inconclusive complete windows.
    assert all(solver.observe(np.zeros((3, 12))) is None for _ in range(38))
    assert solver.observe(np.zeros((3, 12))) == b


def test_no_schedule_in_solver_and_no_early_actuation(monkeypatch):
    # A false alarm must take effect immediately, even before a later and unrelated fault.
    spy_calls, outputs = [], []

    class Spy:
        def observe(self, sample):
            assert sample.shape == (3, 12)
            spy_calls.append(sample.copy())
            return "motor left_hip_roll" if len(spy_calls) == 24 else None

    def rollout(model, weights, read, write, **kwargs):
        data = SimpleNamespace(
            qpos=np.r_[0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, experiment.DEFAULT],
            qvel=np.ones(18),
        )
        for step in range(1, 55):
            action = np.ones(12)
            read(data, action, step * 0.02)
            outputs.append(write(action) - experiment.DEFAULT)
        return {"distance": 0.0, "fell_at": None, "seconds": 5.0}

    monkeypatch.setattr(experiment, "rollout_controller", rollout)
    result, observed, _ = experiment.walk(None, None, 993, 40, "motor left_hip_pitch", Spy())
    assert result["call_step"] == 24 and result["applied_step"] == 25
    assert len(spy_calls) == 24
    expected = np.tile(np.array([0.0, 1.0, 0.25])[None, :, None], (24, 1, 12))
    np.testing.assert_array_equal(spy_calls, expected)
    np.testing.assert_array_equal(observed, expected)
    for step, targets in enumerate(outputs, 1):
        assert (targets[1] < 0) == (step >= 25)
        assert (targets[0] < 0) == (step >= 40)


def test_case_plan_excludes_previous_seeds_and_balances_onsets():
    planned = list(experiment.fresh_cases())
    seeds = {seed for _, seed, _ in planned}
    assert len(seeds) == len(planned) == 360
    assert all(seed >= 2026121200 for seed in seeds)
    assert sum(label == "healthy" for label, _, _ in planned) == 120
    for kind in ("motor", "sensor"):
        runs = [(label, tick) for label, _, tick in planned if label.startswith(kind)]
        assert sorted(t for _, t in runs) == list(range(40, 160))
        assert Counter(label for label, _ in runs) == {f"{kind} {joint}": 10 for joint in experiment.NAMES}


@pytest.mark.parametrize(
    ("truth", "guess", "call", "applied", "verdict"),
    [
        ("healthy", None, None, None, "quiet"),
        ("healthy", "motor left_knee", 50, 51, "false_alarm"),
        ("motor left_knee", None, None, None, "missed"),
        ("motor left_knee", "motor left_knee", 50, 51, "early"),
        ("sensor left_knee", "sensor left_knee", 50, 51, "timely"),
        ("motor left_knee", "sensor left_knee", 51, 52, "wrong"),
        ("motor left_knee", "motor left_knee", 66, 67, "timely"),
        ("motor left_knee", "motor left_knee", 67, 68, "late"),
        ("motor left_knee", "motor left_knee", 56, None, "late"),
    ],
)
def test_credits_only_post_exposure_calls(truth, guess, call, applied, verdict):
    assert experiment.classify(truth, 50, guess, call, applied) == verdict


def test_false_alarm_and_recovery_do_not_cancel_in_the_paired_report():
    passed = {"ok": True, "fell_at": None, "call_step": 48, "applied_step": 49}
    fell = {"ok": False, "fell_at": 2.0, "call_step": 48, "applied_step": 49}
    healthy = {**passed, "call_step": None, "applied_step": None}
    rows = [
        {
            "label": "healthy",
            "onset_step": 40,
            "outcome": "false_alarm",
            "unchanged": passed,
            "monitor": fell,
            "known": passed,
        },
        {
            "label": "motor left_knee",
            "onset_step": 40,
            "outcome": "timely",
            "unchanged": fell,
            "monitor": passed,
            "known": passed,
        },
        {
            "label": "sensor right_knee",
            "onset_step": 40,
            "outcome": "missed",
            "unchanged": passed,
            "monitor": healthy,
            "known": passed,
        },
    ]
    report = experiment.summary(rows)
    assert report["exact"] == 1
    assert report["monitor"]["prevented"] == report["monitor"]["new_falls"] == 1
    assert report["monitor"]["restored"] == report["monitor"]["lost"] == 1
    assert report["delay_ms"]["exact_actions"]["median"] == 180
    assert report["ci95"]["walk_rate_change"] == [0.0, 0.0]
    assert experiment.wilson(0, 120) == pytest.approx([0, 0.031019], abs=1e-6)


def test_old_dev_case_matches_untreated_and_oracle():
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM for the physics test")
    model = experiment.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    weights = dict(np.load(experiment.replay.CONTROLLER / "g1_policy_weights.npz"))
    label, seed, step, _ = next(experiment.replay.cases("dev"))
    row, stream = experiment.trial(model, weights, (label, seed, step))
    ref, _ = experiment.replay.walk(model, weights, seed, step, label)
    assert all(row["unchanged"][k] == v for k, v in ref.items())
    assert row["known"]["ok"]
    assert np.array_equal(row["known"]["distance"], row["stock_m"])
    result = row["monitor"]
    assert len(stream) == (result["call_step"] or round((result["fell_at"] or 5) * 50))
