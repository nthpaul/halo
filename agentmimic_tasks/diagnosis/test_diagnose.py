"""Verify the hidden-fault split, signals, decisions and scorekeeping without simulator dependencies."""

from collections import Counter

import numpy as np
import pytest
from diagnose import HEALTHY, NAMES, SAMPLES, alignment, baseline, cases, prediction, question, summary


def test_disjoint_case_plan():
    seeds = set()
    joints = set()
    for split, n in (("dev", 6), ("test", 24)):
        samples = list(cases(split))
        labels = Counter(label.split()[0] for label, *_ in samples)
        assert labels == {"motor": n, "sensor": n, HEALTHY: n}
        for _, seed, alert, order in samples:
            assert seed not in seeds
            seeds.add(seed)
            assert 40 <= alert <= 79
            assert sorted(order) == list(range(len(NAMES)))
        reserved = {label.split()[1] for label, *_ in samples if label != HEALTHY}
        assert not (joints & reserved)
        joints.update(reserved)
    assert joints == set(NAMES)


@pytest.mark.parametrize("kind", [HEALTHY, "sensor", "motor"])
def test_classify_single_change(kind):
    # Linear motion exactly follows requests with a 40 ms lag until a command or reading is mirrored.
    q = np.arange(SAMPLES)[:, None] * np.ones((1, len(NAMES)))
    v, u = np.ones_like(q), q + 2
    if kind == "sensor":
        v[:, 4] *= -1
    elif kind == "motor":
        u[:, 4] *= -1
    table = alignment(np.stack((q, v, u), axis=1))
    assert baseline(table) == (HEALTHY if kind == HEALTHY else f"{kind} left_ankle_pitch")
    prompt = question(table, np.arange(len(NAMES))[::-1])
    assert all(prompt.count(name) == 1 for name in NAMES)
    assert "item_id" not in prompt and "seed" not in prompt


def test_uninformative_or_missing_observations():
    trace = np.zeros((SAMPLES, 3, len(NAMES)))
    assert np.array_equal(alignment(trace), np.zeros((len(NAMES), 4)))
    with pytest.raises(ValueError):
        alignment(trace[:-1])
    trace[1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        alignment(trace)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"content": "Healthy "}, HEALTHY),
        ({"content": "sensor left_knee"}, "sensor left_knee"),
        ({"content": "motor right_ankle_roll"}, "motor right_ankle_roll"),
        ({"content": "motor right_knee", "finish_reason": "length"}, None),
        ({"content": "motor left_foot"}, None),
        ({"content": "healthy or motor left_knee"}, None),
        ({"content": None}, None),
    ],
)
def test_exact_decisions(answer, expected):
    assert prediction(answer) == expected


def test_invalid_answer_on_healthy_counts_as_error_even_when_walk_succeeds():
    rows = [
        (HEALTHY, None, True, True),
        (HEALTHY, "motor right_hip_roll", True, False),
        ("sensor right_knee", "sensor right_knee", False, True),
        ("motor right_knee", HEALTHY, False, False),
    ]
    result = summary(
        [
            {
                "label": label,
                "guess": guess,
                "correct": label == guess,
                "before": {"fell_at": None if before else 2.0},
                "after": {"fell_at": None if after else 2.0},
                "before_ok": before,
                "after_ok": after,
            }
            for label, guess, before, after in rows
        ]
    )
    assert result["correct"] == result["invalid"] == result["false_repairs"] == 1
    assert result["lost"] == result["restored"] == 1
    assert result["walks_before"] == result["walks_after"] == 2
