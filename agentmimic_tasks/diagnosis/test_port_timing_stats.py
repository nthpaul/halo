"""Paired timing analysis separates losses from gains, including the healthy subset."""

import pytest
from port_timing_stats import compare, outcomes

UP = {"distance": 1.8, "fell_at": None, "push_ticks": 5}
FALL = {"distance": 0.9, "fell_at": 0.88, "push_ticks": 5}


def example():
    first = {
        "steps": 44,
        "first": FALL,
        "calls": {
            "200ms": {"weights": "motor 8", "signals": "healthy"},
            "500ms": {"weights": "motor 8", "signals": "motor 8"},
        },
    }
    replay = {"200ms": {"weights": UP, "signals": FALL}, "500ms": {"weights": FALL, "signals": FALL}}
    return first, replay


def test_same_recording_can_be_saved_early_and_lost_late():
    before, after = example()
    row = outcomes(before, after, 2.0, 0.4)
    assert row == {
        "unchanged": "fell",
        "weights_200ms": "walked",
        "signals_200ms": "fell",
        "weights_500ms": "fell",
        "signals_500ms": "fell",
    }
    assert set(outcomes(None, None, 2.0, 0.4).values()) == {"missing"}


@pytest.mark.parametrize("mutation", ["inactive", "shared", "already_fallen", "missing", "push", "premature"])
def test_corrections_cannot_rewrite_the_past(mutation):
    before, after = example()
    if mutation == "inactive":
        after["200ms"]["signals"] = UP
    if mutation == "shared":
        after["500ms"]["signals"] = UP
    if mutation == "already_fallen":
        before.update(steps=25, first=dict(FALL, fell_at=0.5))
        after["200ms"]["signals"] = before["first"]
    if mutation == "missing":
        before = None
    if mutation == "push":
        after["200ms"]["weights"] = dict(UP, push_ticks=0)
    if mutation == "premature":
        after["200ms"]["weights"] = dict(FALL, fell_at=0.2, push_ticks=0)
    with pytest.raises(ValueError):
        outcomes(before, after, 2.0, -0.4)


def test_preventing_a_fall_is_distinct_from_a_successful_walk():
    base = ["fell", "fell", "walked", "short", "fell", "missing"]
    method = ["short", "walked", "fell", "walked", "unstable", "missing"]
    result = compare(base, method, None)
    assert result["fall_reduction"]["gained"] == 2
    assert result["fall_reduction"]["lost"] == 1
    assert result["walk_change"]["gained"] == 2
    assert result["walk_change"]["lost"] == 1
    assert result["fall_reduction"]["delta"] == 1 / 6
