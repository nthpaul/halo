"""Tests for counting repeat outcomes and costs from public score fields."""

import hashlib

import pytest
from compare_runs import agreement, difference, efficiency, sensitivity, walking


def fixtures():
    def row(i, seed):
        return {
            "seed": seed,
            "item_id": f"m{i}",
            "score": 1.0 if i == 0 or seed == 1 else 0.0,
            "completion_tokens": 10,
            "error": None,
        }

    return [row(i, seed) for seed in range(3) for i in range(2)]


def test_completion_cost_includes_all_failures_and_zero_success():
    rows = fixtures()
    rows[1].update(error="failed", completion_tokens=100)
    stats = efficiency(rows)
    assert stats["tokens"] == 150
    assert stats["tokens_per_success"] == 37.5
    assert stats["passes"] == 4
    assert efficiency([{**r, "score": 0.999} for r in rows])["tokens_per_success"] is None


def test_sensitivity_keeps_the_original_denominator_and_strict_threshold():
    before = fixtures()
    after = fixtures()
    before[0]["score"] = 0.999
    after[1]["error"] = "failed"
    after[3]["score"] = 0.95
    table = sensitivity(before, after)
    assert list(table) == ["0.9", "0.99", "0.999", "0.9999", "0.99999"]
    assert table["0.9"]["base"] == 4 and table["0.9"]["trained"] == 4
    assert table["0.99"]["trained"] == 3
    assert table["0.99"]["paired"]["delta"] == pytest.approx(-1 / 6)
    assert table["0.999"]["base"] == 3
    assert table["0.999"]["paired"] == difference(before, after)


def test_manual_not_request_is_unit():
    first = fixtures()
    second = [{**r, "score": 1.0} for r in first]
    result = difference(first, second)
    assert result["delta"] == pytest.approx(1 / 3)
    assert result["problems_up"] == 1 and result["problems_tied"] == 1 and result["problems_down"] == 0
    assert result["interval_95"] == pytest.approx([0, 2 / 3])
    with pytest.raises(ValueError):
        difference(first, second[::-1])
    with pytest.raises(ValueError):
        difference(first, second[:-1])
    with pytest.raises(ValueError):
        difference(first[:-1], second[:-1])


def test_agreement_matches_seeds_and_excludes_empty_text():
    first = [
        {**r, "answer_sha256": hashlib.sha256(text).hexdigest()}
        for r, text in zip(fixtures(), (b"a", b"", b"b", b"c", b"d", b""), strict=True)
    ]
    second = [dict(r) for r in first]
    second[0].update(score=0.999, answer_sha256=hashlib.sha256(b"z").hexdigest())
    second[1].update(score=1.0, answer_sha256=hashlib.sha256(b"x").hexdigest())
    second[3].update(answer_sha256=hashlib.sha256(b"y").hexdigest())
    assert agreement(first, second) == {
        "attempts": 6,
        "passed_both": 3,
        "failed_both": 1,
        "passed_primary_only": 1,
        "passed_repeat_only": 1,
        "same_nonempty_answer": 2,
        "empty_both": 1,
    }
    with pytest.raises(ValueError):
        agreement([], [])
    with pytest.raises(ValueError):
        agreement(first, second[1:])
    with pytest.raises(ValueError):
        agreement(first, second[::-1])


def test_walks_and_scores_must_refer_to_identical_attempts():
    first = fixtures()
    first[1]["error"] = "failed"
    second = [{**r, "error": None, "score": 1.0} for r in first]
    observed = []
    for b, t in zip(first, second, strict=True):
        runs = {}
        for k, row in (("base", b), ("trained", t)):
            if row["error"]:
                runs[k] = {"status": "missing", "walked": False}
            else:
                runs[k] = {"status": "walked", "walked": True, "score": row["score"]}
        observed.append({"item_id": b["item_id"], "seed": b["seed"], "runs": runs})
    observed[2]["runs"]["base"].update(walked=False, status="fell")
    check = walking({"base": first, "trained": second}, observed[::-1])
    assert check["base"]["passed_but_did_not_walk"] == 1
    assert check["base"]["walked_but_did_not_pass"] == 1
    assert check["base"]["missing"] == 1
    assert check["trained"]["walked"] == 6
    assert check["walk_rate"]["delta"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        walking({"base": first, "trained": second}, observed + observed[:1])
    observed[0]["runs"]["base"]["score"] = 0.6
    with pytest.raises(ValueError):
        walking({"base": first, "trained": second}, observed)
