"""Counterfactual checks for the fast command-response experiment."""

import numpy as np
import pytest
from diagnose import NAMES

pytest.importorskip("mujoco")
from edge_eval import ARMS, CONDITIONS, classify, noisy, schedule, summarize


def test_pairing_and_balance():
    cases = list(schedule())
    assert cases == list(schedule())
    assert [s[0] for s in cases] == list(range(1254000, 1254120))
    assert sorted(s[1] for s in cases) == sorted(list(range(12)) * 10)
    assert sorted(s[2] for s in cases) == list(range(40, 160))
    assert sorted((s[3] - 1) // 10 for s in cases) == list(range(40, 160))
    assert sorted(s[4] for s in cases) == [-1] * 60 + [1] * 60
    assert set(CONDITIONS) == {"healthy", "bump", "motor", "both", "synchronized"}


def test_noise_shared_only_on_common_samples():
    samples, edges = np.zeros((200, 3, 12)), np.zeros((199, 4, 12))
    a, b = noisy(samples, edges, 751, 0.01)
    c, d = noisy(samples[:80], edges[:79], 751, 0.01)
    np.testing.assert_array_equal(a[:-1, 1], b[:, 1])
    np.testing.assert_array_equal(a[:80], c)
    np.testing.assert_array_equal(b[:79], d)
    assert not samples.any() and not edges.any()
    assert not a[:, 0].any() and not a[:, 2].any() and not b[:, 3].any()
    assert b[:, :3].std() == pytest.approx(0.01, rel=0.04)
    x, y = noisy(samples, edges, 751, 0.0)
    np.testing.assert_array_equal(x, samples)
    np.testing.assert_array_equal(y, edges)


@pytest.mark.parametrize(
    "arm,call,applied,correct",
    [
        ("edge", 40, 41, True),
        ("edge", 39, 40, False),
        ("edge", 40, None, False),
        ("immediate", 40, 41, False),
        ("immediate", 41, 42, True),
        ("confirm", 45, 46, True),
        ("confirm", 45, None, False),
    ],
)
def test_eligibility(arm, call, applied, correct):
    result = {"call": call, "decision": "motor " + NAMES[2], "applied": applied}
    assert classify(arm, result, 2, 40) is correct
    assert not classify(arm, result, 3, 40)
    assert not classify(arm, result, None, 40)


def test_paired_falls_are_not_net_counts():
    def record(before, after):
        control = {"fall": before, "ok": before is None}
        run = {
            "fall": after,
            "ok": after is None,
            "applied": 25,
            "decision": "motor " + NAMES[1],
            "call": 24,
        }
        return {"onset": 20, "motor": 1, "unchanged": control, **dict.fromkeys(ARMS, run)}

    counts = summarize([record(100, None), record(None, 100)])
    assert counts["unchanged_falls"] == 1
    for arm in ARMS:
        stats = counts[arm]
        assert stats["correct"] == 2 and stats["wrong"] == 0
        assert stats["prevented"] == stats["induced"] == stats["falls"] == 1
        assert stats["median_delay_ms"] == 100
