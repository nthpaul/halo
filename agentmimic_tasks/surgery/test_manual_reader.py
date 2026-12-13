"""A hand-written reader for the two published G1 manual formats."""

import re

import numpy as np
import pytest
from manual_reader import edit, parse
from prompt_variants import question
from surgery_hw import generate

DEV = [it for it in generate(32101, 400) if it.network == "g1"][:32]


@pytest.mark.parametrize("variant", ["standard", "notes"])
def test_reader_round_trips_inputs_from_both_printers(variant):
    for item in DEV:
        text = question(item, variant)
        result = parse(text)
        assert result.source == item.source
        assert result.target.joints == item.target.joints
        assert result.target.motors == item.target.motors
        assert result.target.layout == item.target.layout
        np.testing.assert_allclose(result.target.motor_matrix(), item.target.motor_matrix(), rtol=1e-6)
        np.testing.assert_allclose(result.target.imu_matrix(), item.target.imu_matrix(), atol=2e-6)
        assert question(result, variant) == text


@pytest.mark.parametrize("variant", ["standard", "notes"])
def test_controller_can_use_only_text_and_weights(variant):
    for family in ("g1_real:direct", "g1_real:linkage"):
        item = next(it for it in DEV if it.recipe == family)
        weights = item.weights()
        score, error = item.score(edit(question(item, variant), weights), item.weights())
        assert error is None
        assert score > 0.999


def test_fail_closed_outside_grammar():
    text = question(DEV[0])
    bad_inputs = [
        text.replace("0 | M", "1 | M", 1),
        text.replace("0.25, cmd_scale", "0.5, cmd_scale", 1),
        text.replace("gear | encoder", "gear | degrees", 1),
        re.sub(r"  \w+: home [^\n]+\n", "", text, count=1),
        re.sub(r"\d+ \| M[^\n]+\n", "", text, count=1),
        text.replace("deg = [", "deg = [1, ", 1),
        text.replace("clock[", "clock[0:", 1),
        "Here is a different task. " + text,
        question(DEV[0], "example"),
    ]
    for bad in bad_inputs:
        assert bad != text
        with pytest.raises(ValueError):
            parse(bad)
