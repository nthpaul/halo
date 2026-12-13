"""The ablation must change only the memory of the controller's previous output."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
import command_history as history  # noqa: E402


def test_forget_only_the_units_of_the_previous_action():
    for it in history.hw.generate(32101, 40):
        weights = it.weights()
        fixed = history.hw.reference_edit(weights, it)
        partial = history.forget_units(weights, fixed, it)
        key = history.hw.input_key(weights)
        start = it.target.slices()["last_action"]
        expected = fixed[key].copy()
        expected[:, start] = weights[key][:, it.source.slices()["last_action"]]
        for k in partial:
            np.testing.assert_array_equal(partial[k], expected if k == key else fixed[k])
        assert not np.array_equal(partial[key], fixed[key])
        assert history.first_action_gap(it, fixed, partial) < 1e-12
