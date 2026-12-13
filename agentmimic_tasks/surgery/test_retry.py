"""A second sample is allowed only after a visible program or weight format error."""

import pytest
from retry import choose, compare, evaluate


@pytest.mark.parametrize(
    ("errors", "expected"),
    [
        ([None, "failed", None], 0),
        (["failed", None, None], 1),
        (["failed", "failed", None], 2),
        (["failed"] * 3, None),
    ],
)
def test_choose_has_no_access_to_scores(errors, expected):
    assert choose(errors) == expected


@pytest.mark.parametrize("errors", [[], [None], [None] * 4, ["unexpected", None, None], [False, None, None]])
def test_missing_or_unknown_status_stops_recount(errors):
    with pytest.raises(ValueError):
        choose(errors)


def batch(statuses):
    return [
        {
            "item_id": key,
            "seed": i,
            "error": "failed" if sequence[i] is None else None,
            "score": sequence[i] or 0.0,
            "completion_tokens": 10 + i,
        }
        for i in range(3)
        for key, sequence in statuses.items()
    ]


def test_stops_at_first_loadable_answer_and_charges_earlier_failures():
    rows = batch({"a": [0, 1, 1], "b": [None, 1, 0], "c": [None, None, None], "d": [None, 0.999, 1]})
    walks = {(row["seed"], row["item_id"]): row["seed"] == 1 and row["score"] > 0 for row in rows}
    report = evaluate(rows, walks)
    assert report["accepted_seed"] == [0, 1, None, 1]
    first = report["first"]
    assert first["attempts"] == 4 and first["passes"] == 0 and first["tokens_per_pass"] is None
    retry = report["retry"]
    assert retry["attempts"] == 8 and retry["no_edit"] == 1
    assert retry["passes"] == 1 and retry["walked"] == 2 and retry["wrong_edits"] == 2
    assert retry["tokens"] == 85 and retry["tokens_per_pass"] == 85
    assert retry["mean_tokens"] == 85 / 4
    assert report["pass_rate_change"]["delta"] == 0.25


def test_compare_matches_manual_to_manual():
    left = evaluate(batch({"a": [None, 1, 1], "b": [0, 1, 1]}))
    right = evaluate(batch({"a": [1, 1, 1], "b": [None, None, 1]}))
    result = compare(left, right)
    assert result["retry"]["delta"] == 0.5
    assert result["first"]["delta"] == 0.5
    assert result["retry"]["problems_tied"] == 1
    with pytest.raises(ValueError):
        compare(left, evaluate(batch({"b": [0, 0, 0], "a": [1, 1, 1]})))


def test_require_complete_matched_inputs():
    rows = batch({"a": [1, 0, 1], "b": [None, 0, 0]})
    for bad in ([], rows[:-1], rows[::-1], rows + rows, [rows[1], *rows[1:]]):
        with pytest.raises(ValueError):
            evaluate(bad)
    with pytest.raises(ValueError):
        evaluate(rows, {})
