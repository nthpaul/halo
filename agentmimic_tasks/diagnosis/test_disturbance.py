"""Protect pulse, censoring and information boundaries without using new physical starts."""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("mujoco")
import disturbance as trial  # noqa: E402


class DisturbanceTest(unittest.TestCase):
    def test_balanced_matched_plan(self):
        starts, times, sides = zip(*trial.schedule(), strict=True)
        self.assertEqual(list(starts), list(range(1146000, 1146120)))
        self.assertEqual(sorted(times), list(range(40, 160)))
        self.assertEqual(set(sides), {-1, 1})
        for lower in range(40, 160, 20):
            self.assertEqual(
                sum(side for t, side in zip(times, sides, strict=True) if lower <= t < lower + 20),
                0,
            )

    def test_force_is_present_for_five_intervals_and_zero_outside(self):
        # A synthetic callback driver checks every force value and simulates one terminal event.
        scene = SimpleNamespace(body=lambda name: SimpleNamespace(id=1), qpos0=np.zeros(19))
        prescribed = np.zeros((75, 3, 6))
        prescribed[53:58, 1, 1] = -55.0

        def driver(model, weights, read, write, **kwargs):
            data = SimpleNamespace(qpos=np.zeros(19), qvel=np.zeros(18), xfrc_applied=np.zeros((3, 6)))
            data.qpos[3] = 1.0
            for i in range(75):
                np.testing.assert_array_equal(data.xfrc_applied, prescribed[i])
                data.qpos[2] = 0.8 if i < 69 else 0.49
                read(data, np.zeros(12), (i + 1) / 50)
                write(np.zeros(12))
            return {"fell_at": 70 * trial.DECIMATION * trial.SIM_DT}

        with patch.object(trial, "rollout_controller", driver):
            result, _, signals = trial.simulate(scene, None, 0, 53, -55.0, (69, "motor right_knee"))
        self.assertEqual(result["force_steps"], 50)
        self.assertAlmostEqual(result["impulse_ns"], -5.5)
        self.assertIsNone(result["applied"])
        self.assertEqual(len(signals), 70)
        self.assertEqual(result["fall"], 70)

    def test_anonymous_forward_only_samples(self):
        source = np.arange(4 * 3 * 12, dtype=float).reshape(4, 3, 12)
        token = object()

        def spy(model, iterator):
            self.assertIs(token, model)
            self.assertIs(iter(iterator), iterator)
            with self.assertRaises(TypeError):
                _ = iterator[0]
            for expected in source:
                frame = next(iterator)
                self.assertIs(type(frame), np.ndarray)
                self.assertFalse(np.shares_memory(frame, source))
                np.testing.assert_array_equal(frame, expected)
            return dict.fromkeys(trial.ARMS), []

        with patch.object(trial.confirmation, "decisions", spy):
            trial.observe_only(token, source)

    def test_force_timing_bins(self):
        actual = [trial.phase(t, 50) for t in (49, 50, 51, 55, 56)]
        self.assertEqual(actual, ["before", "onset", "during", "during", "after"])

    @unittest.skipUnless(os.environ.get("SCENE"), "set SCENE for previous healthy anchor")
    def test_previous_healthy_start_is_unchanged(self):
        scene, weights, dynamics = trial.confirmation.setup(Path(os.environ["SCENE"]))
        plain, _, samples = trial.simulate(scene, weights, 7002, 53, 0.0)
        self.assertAlmostEqual(plain["distance"], 2.2306838034898284)
        self.assertIsNone(plain["fall"])
        self.assertEqual(plain["force_steps"], 0)
        self.assertEqual(trial.observe_only(dynamics, samples), (dict.fromkeys(trial.ARMS), []))


if __name__ == "__main__":
    unittest.main()
