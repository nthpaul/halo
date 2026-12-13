"""Check hidden fault schedules, noise isolation and the two monitors on a development walk."""

import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from diagnose import HEALTHY, NAMES
from response_model import fit

pytest.importorskip("mujoco")
import monitor_eval  # noqa: E402
import response_eval  # noqa: E402


def test_trial_schedules_balanced_and_disjoint():
    seen = {seed for _, seed, _ in monitor_eval.fresh_cases()}
    for setting, repeats, start in [("clean", 2, 40), ("stress", 1, 1)]:
        plan = response_eval.cases(setting)
        assert len(plan) == 360 * repeats
        for _, seed, _ in plan:
            assert seed not in seen
            seen.add(seed)
        for kind in ("motor", "sensor", HEALTHY):
            group = [(label, t) for label, _, t in plan if label.split()[0] == kind]
            assert Counter(t for _, t in group) == dict.fromkeys(range(start, start + 120), repeats)
            if kind != HEALTHY:
                assert Counter(label for label, _ in group) == {f"{kind} {name}": 10 * repeats for name in NAMES}


def test_noise_is_on_the_monitor_copy_only():
    frame = np.ones((3, 12))
    left = response_eval.Observer(monitor_eval.Monitor(), "stress", 42)
    right = response_eval.Observer(monitor_eval.Monitor(), "stress", 42)
    left.observe(frame)
    right.observe(frame)
    assert np.array_equal(frame, np.ones((3, 12)))
    assert np.array_equal(left.samples, right.samples)
    assert np.array_equal(left.samples[0][2], frame[2])
    assert not np.array_equal(left.samples[0][:2], frame[:2])


def test_paired_development_walk():
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM for the physics test")
    model = response_eval.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    weights = dict(np.load(response_eval.replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False))
    dynamics = fit([response_eval.calibration_walk(model, weights, seed) for seed in range(36100, 36132)])
    label, seed, onset, _ = next(response_eval.replay.cases("dev"))
    arms = response_eval.trial(model, weights, (label, seed, onset), "clean", dynamics)
    left, a = arms["alignment"]
    right, b = arms["response"]
    n = min(len(a), len(b))
    assert np.array_equal(a[:n], b[:n])
    assert left["unchanged"] == right["unchanged"]
    assert right["monitor"]["decision"] == label and right["monitor"]["applied_step"] > onset
