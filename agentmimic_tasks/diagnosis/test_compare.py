"""Paired aggregates must preserve the distinction between a diagnosis and a successful reset."""

import pytest
from compare import aggregate, check_ids


@pytest.mark.parametrize("ids", [["a"], ["a", "a"], ["a", "b", "c"], ["b", "c"]])
def test_reject_unmatched_answers(ids):
    with pytest.raises(ValueError):
        check_ids([{"item_id": id_} for id_ in ids], {"a", "b"})
    check_ids([{"item_id": "b"}, {"item_id": "a"}], {"a", "b"})


def test_paired_comparison():
    def row(idx, correct, walk):
        return {
            "item_id": str(idx),
            "label": "motor left_hip_pitch",
            "guess": "motor left_hip_pitch" if correct else "healthy",
            "correct": correct,
            "before": {"fell_at": None},
            "after": {"fell_at": None if walk else 1.0},
            "before_ok": False,
            "after_ok": walk,
        }

    base = [row(0, True, True), row(1, False, False)]
    trained = [row(0, False, True), row(1, True, True)]
    result = aggregate({"base": [base, base, base], "trained": [base, trained, trained]})
    assert result["cases"] == 2
    assert result["base"]["total"] == 6
    assert result["trained"]["correct"] == result["base"]["correct"] == 3
    assert result["paired"]["correct"] == {"both": 1, "neither": 1, "base_only": 2, "trained_only": 2}
    assert result["paired"]["after_ok"] == {"both": 3, "neither": 1, "base_only": 0, "trained_only": 2}
    assert [s["walks_after"] for s in result["trained"]["per_seed"]] == [1, 2, 2]
    with pytest.raises(ValueError):
        aggregate({"base": [base, base, base], "trained": [base, trained, trained[::-1]]})
