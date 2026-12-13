"""Compare paired walks, resampling whole hardware cases and retaining all three attempts together."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("base", "trained")
SEEDS = (0, 1, 2)
MIN_SCORE = 0.999  # strict threshold for the separate physical joint-command test
RESAMPLES = 10_000


def _counts(rows: list[dict], arm: str) -> dict:
    status = Counter(row["runs"][arm]["status"] for row in rows)
    return {"walked": status["walked"], "total": len(rows), "rate": status["walked"] / len(rows), "status": status}


def _score_table(rows: list[dict], arm: str) -> dict:
    table = {"both": 0, "score_only": 0, "walk_only": 0, "neither": 0, "no_rollout": 0}
    labels = {(True, True): "both", (True, False): "score_only", (False, True): "walk_only", (False, False): "neither"}
    for row in rows:
        run = row["runs"][arm]
        if run["distance"] is None:
            table["no_rollout"] += 1
        else:
            table[labels[run["score"] > MIN_SCORE, run["walked"]]] += 1
    return table


def summarize(rows: list[dict]) -> dict:
    """Require ordered, complete pairs so a truncated batch cannot silently change the denominator."""
    ids = dict.fromkeys(row["item_id"] for row in rows)
    if not ids or [(r["item_id"], r["seed"]) for r in rows] != [(i, s) for i in ids for s in SEEDS]:
        raise ValueError("expected one row for each seed of each case, in order")

    labels = {
        (True, True): "both",
        (True, False): "base_only",
        (False, True): "trained_only",
        (False, False): "neither",
    }
    pairs = dict.fromkeys(labels.values(), 0)
    differences, used = [], set()
    examples, fallback = {}, {}
    for row in rows:
        base, trained = (row["runs"][arm] for arm in ARMS)
        label = labels[base["walked"], trained["walked"]]
        pairs[label] += 1
        differences.append(int(trained["walked"]) - int(base["walked"]))
        # Take the first filmable pair for each outcome. Prefer distinct cases when available.
        if label not in examples and base["distance"] is not None and trained["distance"] is not None:
            example = {"item_id": row["item_id"], "seed": row["seed"]}
            fallback.setdefault(label, example)
            if row["item_id"] not in used:
                examples[label] = example
                used.add(row["item_id"])

    per_case = np.array(differences).reshape(len(ids), len(SEEDS)).mean(axis=1)
    draws = np.random.default_rng(0).choice(per_case, size=(RESAMPLES, len(ids))).mean(axis=1)
    by_recipe = {}
    for recipe in sorted({r["recipe"] for r in rows}):
        subset = [r for r in rows if r["recipe"] == recipe]
        by_recipe[recipe] = {arm: _counts(subset, arm) for arm in ARMS}
    return {
        "items": len(ids),
        "seeds": SEEDS,
        "arms": {arm: _counts(rows, arm) for arm in ("stock", "rewired", "reference", *ARMS)},
        "difference": {
            "estimate": float(per_case.mean()),
            "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "resamples": RESAMPLES,
            "unit": "item",
            "seed": 0,
        },
        "pairs": pairs,
        "by_recipe": by_recipe,
        "score_vs_walk": {arm: _score_table(rows, arm) for arm in ARMS},
        "max_reference_gap_m": max(
            abs(r["runs"]["stock"]["distance"] - r["runs"]["reference"]["distance"]) for r in rows
        ),
        "examples": fallback | examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--trials", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    items = [json.loads(line) for line in args.items.read_text().splitlines()]
    rows = [json.loads(line) for line in args.trials.read_text().splitlines()]
    expected = [(i["item_id"], i["content_hash"], i["recipe"]) for i in items for _ in SEEDS]
    if [(r["item_id"], r["content_hash"], r["recipe"]) for r in rows] != expected:
        raise ValueError("trials do not match the locked manifest")
    stats = summarize(rows)
    with args.out.open("x") as file:
        json.dump(stats, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
