"""Verify the paired walking comparison without a simulator or model."""

import pytest
from walking_stats import summarize


def make_trials():
    # Two opposite outcomes, repeated three times each. The sampling unit stays the case.
    walked = {"walked": True, "status": "walked", "distance": 4.0}
    fell = {"walked": False, "status": "fell", "distance": 0.1}
    rows = []
    for name, base, trained in (("a", fell, walked), ("b", walked, fell)):
        for seed in range(3):
            runs = {
                "stock": walked,
                "reference": walked,
                "rewired": fell,
                "base": {**base, "score": 0.999},
                "trained": {**trained, "score": 1.0},
            }
            rows.append({"item_id": name, "seed": seed, "recipe": "direct", "runs": runs})
    return rows


def test_pair_seeds_within_each_case():
    result = summarize(make_trials())
    assert result["arms"]["trained"]["rate"] == 0.5
    assert result["difference"]["estimate"] == 0
    assert result["difference"]["ci95"] == [-1, 1]
    assert result["pairs"] == {"base_only": 3, "trained_only": 3, "neither": 0, "both": 0}
    assert result["score_vs_walk"]["base"]["walk_only"] == 3
    assert result["score_vs_walk"]["trained"]["score_only"] == 3


def test_missing_answers_count_even_though_only_real_runs_can_be_filmed():
    trials = make_trials()
    trials[0]["runs"]["trained"] = {"status": "missing", "walked": False, "distance": None}
    result = summarize(trials)
    assert result["arms"]["trained"]["walked"] == 2
    assert result["arms"]["trained"]["total"] == 6
    assert result["score_vs_walk"]["trained"]["no_rollout"] == 1
    assert result["examples"]["trained_only"] == {"item_id": "a", "seed": 1}
    assert "neither" not in result["examples"]


def test_incomplete_or_duplicate_pairs_are_rejected():
    rows = make_trials()
    for malformed in ([], rows[:-1], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError):
            summarize(malformed)
