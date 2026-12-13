"""Recount matched pass rates, walking and token costs from the compact logs on CPU."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from read_results import analyze
from transfer import ITEM_SEED, RUN_SEEDS, THRESHOLD, paired, problems, read_rows


def identity(r):
    return r["seed"], r["item_id"]


def efficiency(rows):
    tokens = sum(r["completion_tokens"] for r in rows)
    n = sum(r["score"] > THRESHOLD for r in rows)
    return {
        "answers": len(rows),
        "passes": n,
        "tokens": tokens,
        "tokens_per_success": tokens / n if n else None,
    }


def agreement(primary, repeat):
    """Compare actual scores and nonempty answer text separately on the same requests."""
    if not primary or len(primary) != len(repeat):
        raise ValueError("expected two complete runs")
    empty = hashlib.sha256(b"").hexdigest()
    counts = Counter()
    for first, second in zip(primary, repeat, strict=True):
        if identity(first) != identity(second):
            raise ValueError("unmatched item or seed")
        counts[first["score"] > THRESHOLD, second["score"] > THRESHOLD] += 1
        if first["answer_sha256"] == second["answer_sha256"]:
            counts["empty_both" if first["answer_sha256"] == empty else "same_nonempty_answer"] += 1
    return {
        "attempts": len(primary),
        "passed_both": counts[True, True],
        "failed_both": counts[False, False],
        "passed_primary_only": counts[True, False],
        "passed_repeat_only": counts[False, True],
        "same_nonempty_answer": counts["same_nonempty_answer"],
        "empty_both": counts["empty_both"],
    }


def difference(left, right, measure=lambda r: r["score"] > THRESHOLD):
    """Right minus left. Resample complete manuals across the same three seeds."""
    keys = [identity(r) for r in left]
    manuals = [key for seed, key in keys if seed == RUN_SEEDS[0]]
    if (
        not manuals
        or len(set(manuals)) != len(manuals)
        or keys != [(s, key) for s in RUN_SEEDS for key in manuals]
        or keys != [identity(r) for r in right]
    ):
        raise ValueError("unmatched manuals or seeds")
    deltas = [int(measure(b)) - int(measure(a)) for a, b in zip(left, right, strict=True)]
    return paired(np.asarray(deltas).reshape(len(RUN_SEEDS), -1))


def sensitivity(base, trained):
    """Descriptive only. Keep every attempt, including missing edits with score zero."""
    table = {}
    for cutoff in (0.9, 0.99, 0.999, 0.9999, 0.99999):

        def passes(row, limit=cutoff):
            return row["score"] > limit

        table[str(cutoff)] = {
            "base": sum(map(passes, base)),
            "trained": sum(map(passes, trained)),
            "paired": difference(base, trained, passes),
        }
    return table


def walking(arms, trials):
    mapping = {identity(t): t["runs"] for t in trials}
    if len(mapping) != len(trials):
        raise ValueError("duplicate simulation")
    outcome = {}
    by_arm = {}
    for arm, rows in arms.items():
        if set(mapping) != {identity(r) for r in rows}:
            raise ValueError("missing simulation")
        passed_only = walked_only = 0
        results = []
        for row in rows:
            run = mapping[identity(row)][arm]
            status = run["status"]
            if run["walked"] != (status == "walked") or (row["error"] is not None) != (status == "missing"):
                raise ValueError("inconsistent execution status")
            if status in {"fell", "walked", "short"}:
                if not np.isclose(run["score"], row["score"], rtol=0, atol=1e-7) or (run["score"] > THRESHOLD) != (
                    row["score"] > THRESHOLD
                ):
                    raise ValueError("incorrect controller score in walking log")
            elif status not in {"invalid", "unstable", "missing"}:
                raise ValueError("unknown simulation status")
            passed = row["score"] > THRESHOLD
            passed_only += int(passed and not run["walked"])
            walked_only += int(run["walked"] and not passed)
            results.append({**row, "status": status, "walked": run["walked"]})
        counts = Counter(r["status"] for r in results)
        outcome[arm] = {
            **{k: counts[k] for k in ("walked", "fell", "short", "invalid", "unstable", "missing")},
            "passed_but_did_not_walk": passed_only,
            "walked_but_did_not_pass": walked_only,
        }
        by_arm[arm] = results
    outcome["walk_rate"] = difference(by_arm["base"], by_arm["trained"], lambda r: r["walked"])
    return outcome


def checked_runs(folder):
    primary = problems(ITEM_SEED)
    short = problems(32104)
    records = {}
    for name, items, spec in [
        ("primary", primary, {"base": "standard", "trained": "standard"}),
        ("replay", primary, {"base": "standard", "trained": "standard"}),
        ("notes", primary, {"base": "notes", "trained": "notes"}),
        ("example", primary, {"base": "example"}),
        ("budget", short, {"base": "standard", "trained": "standard", "example": "example"}),
    ]:
        logs = read_rows(folder / (name + ".jsonl"))
        if len(logs) != len(spec) * len(items) * len(RUN_SEEDS):
            raise ValueError(f"incorrect answer count for {name}")
        group = {}
        for arm, variant in spec.items():
            rows = [r for r in logs if r["arm"] == arm]
            analyze(rows, items, (arm,), variant)
            if name == "budget" and any(r["completion_tokens"] > 4096 for r in rows):
                raise ValueError("over the short limit")
            group[arm] = rows
        records[name] = group
    return records


def recount(folder):
    records = checked_runs(folder)
    reference = records["primary"]
    comparisons = {}
    for key in ("primary", "replay", "notes", "budget"):
        current = records[key]
        comparisons[key] = difference(current["base"], current["trained"])
    for arm in ("base", "trained"):
        comparisons["rewording_effect_" + arm] = difference(reference[arm], records["notes"][arm])
    comparisons["trained_minus_example"] = difference(records["example"]["base"], reference["trained"])
    comparisons["short_trained_minus_example"] = difference(records["budget"]["example"], records["budget"]["trained"])
    for label in ("direct", "linkage"):
        groups = [[r for r in reference[arm] if r["recipe"] == "g1_real:" + label] for arm in ("base", "trained")]
        comparisons["primary_" + label] = difference(*groups)
    return {
        "walking": walking(reference, read_rows(folder / "walking/trials.jsonl")),
        "sensitivity": {
            name: sensitivity(group["base"], group["trained"]) for name, group in records.items() if "trained" in group
        },
        "agreement": {arm: agreement(reference[arm], records["replay"][arm]) for arm in reference},
        "pass_rate_changes": comparisons,
        "completion_cost": {k: {a: efficiency(rows) for a, rows in v.items()} for k, v in records.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(recount(args.folder), indent=2, allow_nan=False))  # noqa: T201
