"""Check the small results file without running a model or executing generated code."""

import hashlib

import pytest
from prompt_variants import question
from read_results import analyze, compact
from transfer import ITEM_SEED, RUN_SEEDS, problems

ITEMS = problems(ITEM_SEED, 3)


def logs():
    for arm in ("base", "trained"):
        for seed in RUN_SEEDS:
            for index, item in enumerate(ITEMS):
                score = [0.999, 1, 0] if arm == "base" else [1, 1, 0]
                yield compact(
                    arm,
                    {
                        "seed": seed,
                        "request_seed": seed * 1_000_003 + index,
                        "item_id": item.item_id,
                        "recipe": item.recipe,
                        "prompt_sha256": hashlib.sha256(question(item).encode()).hexdigest(),
                        "score": score[index],
                        "content": "private text",
                        "error": "private details" if index == 2 else None,
                        "finish_reason": "length" if index == 1 else "stop",
                        "completion_tokens": [2048, 32000, 512][index],
                    },
                )


def test_preserve_failures_and_distinguish_early_stops_from_passes():
    rows = list(logs())
    assert "private" not in str(rows)
    report = analyze(rows, ITEMS, ("base", "trained"))
    assert report["base"]["passed"] == 3
    assert report["trained"]["passed"] == 6
    assert report["base"]["errors"] == 3
    assert report["trained"]["truncated"] == 3
    assert report["trained"]["stopped_and_passed"]["2048"] == 3
    assert report["trained"]["stopped_and_passed"]["32000"] == 3
    assert report["base"]["stopped_and_passed"]["32000"] == 0
    assert report["pass_rate"]["delta"] == pytest.approx(1 / 3)
    assert report["pass_rate"]["problems_up"] == 1
    assert report["pass_rate"]["problems_tied"] == 2
    assert report["paired_counts"] == {"both": 3, "only_trained": 3, "only_base": 0, "neither": 3}


@pytest.mark.parametrize(
    "change",
    [
        {"arm": "base"},
        {"seed": 1},
        {"request_seed": 42},
        {"prompt_sha256": "d" * 64},
        {"item_id": ITEMS[1].item_id},
        {"error": "failed"},
        {"score": float("nan")},
        {"completion_tokens": -1},
        {"finish_reason": "error"},
        {"answer_sha256": ""},
    ],
)
def test_reject_corrupt_or_unpaired_records(change):
    rows = list(logs())
    rows[9].update(change)
    with pytest.raises(ValueError):
        analyze(rows, ITEMS, ("base", "trained"))


def test_one_shot_uses_only_the_untrained_arm_and_all_three_seeds():
    rows = list(logs())[:9]
    assert set(analyze(rows, ITEMS, ("base",))) == {"base"}
    with pytest.raises(ValueError):
        analyze(rows[:-1], ITEMS, ("base",))
    with pytest.raises(ValueError):
        analyze(rows + rows, ITEMS, ("base",))
