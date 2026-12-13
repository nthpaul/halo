"""Estimate a separate retry policy from stored answers. The official score includes every attempt.

An installer can tell if a program runs and returns finite arrays of the right shapes and names.
That information is enough to stop asking for new answers. It cannot tell whether the robot walks.
Use the first structurally valid edit, even when a later edit would have scored better.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_runs import checked_runs, identity, walking
from transfer import RUN_SEEDS, THRESHOLD, paired, read_rows


def choose(errors):
    """Decide using only the three visible structural error flags in seed order."""
    if len(errors) != len(RUN_SEEDS) or any(e not in (None, "failed") for e in errors):
        raise ValueError("expected a structural status for each seed")
    return next((i for i, error in enumerate(errors) if error is None), None)


def change(before, after):
    return paired(np.asarray([after], dtype=int) - np.asarray([before], dtype=int))


def measure(groups, choices, limit, walks):
    costs = [limit if i is None else i + 1 for i in choices]
    selected = [rows[i] if i is not None else None for rows, i in zip(groups, choices, strict=True)]
    passed = [r is not None and r["score"] > THRESHOLD for r in selected]
    tokens = sum(r["completion_tokens"] for rows, n in zip(groups, costs, strict=True) for r in rows[:n])
    result = {
        "manuals": len(selected),
        "attempts": sum(costs),
        "no_edit": selected.count(None),
        "wrong_edits": len(selected) - selected.count(None) - sum(passed),
        "passes": sum(passed),
        "pass_rate": sum(passed) / len(selected),
        "passed": passed,
        "tokens": tokens,
        "mean_tokens": tokens / len(selected),
        "tokens_per_pass": tokens / sum(passed) if any(passed) else None,
    }
    if walks is not None:
        result["walked"] = sum(r is not None and walks[identity(r)] for r in selected)
    return result


def evaluate(rows, walks=None):
    manuals = [r["item_id"] for r in rows if r["seed"] == RUN_SEEDS[0]]
    keys = [(s, item) for s in RUN_SEEDS for item in manuals]
    if not manuals or len(set(manuals)) != len(manuals) or keys != list(map(identity, rows)):
        raise ValueError("expected complete samples in seed and manual order")
    if walks is not None and set(keys) != walks.keys():
        raise ValueError("expected walking records for every attempt")
    groups = [rows[i :: len(manuals)] for i in range(len(manuals))]
    choices = [choose([r["error"] for r in group]) for group in groups]
    first = measure(groups, [0 if pick == 0 else None for pick in choices], 1, walks)
    retry = measure(groups, choices, len(RUN_SEEDS), walks)
    return {
        "manuals": manuals,
        "accepted_seed": [RUN_SEEDS[i] if i is not None else None for i in choices],
        "first": first,
        "retry": retry,
        "pass_rate_change": change(first["passed"], retry["passed"]),
    }


def compare(left, right):
    if left["manuals"] != right["manuals"]:
        raise ValueError("expected matched manuals")
    return {policy: change(left[policy]["passed"], right[policy]["passed"]) for policy in ("first", "retry")}


def recount(folder):
    runs = checked_runs(folder)
    trials = read_rows(folder / "walking/trials.jsonl")
    walking(runs["primary"], trials)
    results = {}
    for name, group in runs.items():
        results[name] = {}
        for arm, rows in group.items():
            walks = {identity(r): r["runs"][arm]["walked"] for r in trials} if name == "primary" else None
            results[name][arm] = evaluate(rows, walks)
    differences = {
        k: compare(results[k]["base"], results[k]["trained"]) for k in ("primary", "replay", "notes", "budget")
    }
    differences["trained_minus_example"] = compare(results["example"]["base"], results["primary"]["trained"])
    differences["short_trained_minus_example"] = compare(results["budget"]["example"], results["budget"]["trained"])
    return {"results": results, "pass_rate_changes": differences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(recount(args.folder), indent=2, allow_nan=False))  # noqa: T201
