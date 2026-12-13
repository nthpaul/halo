"""Recount interventions during the original port walks using only the numeric records."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from port_stats import ARMS, FAULTS, RESAMPLES, check_schedule, finite, paired, require, status

TIMES = {"200ms": 10, "500ms": 25}
READERS = ("weights", "signals")
RULES = ("unchanged", *(f"{reader}_{time}" for time in TIMES for reader in READERS))


def outcomes(before, after, reference, push):
    require((before is None) == (after is None), "changed installation")
    if before is None:
        return dict.fromkeys(RULES, "missing")
    original = before["first"]
    row = {"unchanged": status(original, reference)}
    require(set(after) == set(TIMES), "missing decision window")
    for time, ticks in TIMES.items():
        known = {"healthy": original, "invalid": original}
        require(set(after[time]) == set(READERS), "missing reader")
        for method in READERS:
            fix = before["calls"][time][method]
            result = after[time][method]
            if before["steps"] <= ticks:
                require(result == original, "correction after the walk ended")
            require(result == known.setdefault(fix, result), "inconsistent continuation")
            outcome = status(result, reference)
            if outcome != "unstable":
                length = 50 * (result["fell_at"] or 5)
                require(math.isclose(length, round(length)), "invalid fall tick")
                if result != original:
                    require(length > ticks, "effect within observation window")
                expected = min(5, max(0, round(length) - 20)) if push else 0
                require(result["push_ticks"] == expected, "incorrect disturbance")
            row[f"{method}_{time}"] = outcome
    return row


def compare(before, after, draws):
    """Positive differences favor the second policy. Credit only observed falls averted."""
    pair = list(zip(before, after, strict=True))
    upright = ("short", "walked")
    prevented = [a == "fell" and b in upright for a, b in pair]
    induced = [a in upright and b == "fell" for a, b in pair]
    return {
        "fall_reduction": paired(induced, prevented, draws),
        "walk_change": paired([a == "walked" for a in before], [b == "walked" for b in after], draws),
    }


def group(rows, draws=None):
    policies = {name: [r[name] for r in rows] for name in RULES}
    report = {"n": len(rows)}
    for name, runs in policies.items():
        counts = Counter(runs)
        values = {k: counts[k] for k in ("walked", "fell", "short", "unstable", "missing")}
        if name != "unchanged":
            values["vs_unchanged"] = compare(policies["unchanged"], runs, draws)
        report[name] = values
    for time in TIMES:
        label = "weights_" + time
        report[label]["vs_signals"] = compare(policies["signals_" + time], policies[label], draws)
    report["weights_200ms"]["vs_signals_500ms"] = compare(policies["signals_500ms"], policies["weights_200ms"], draws)
    return report


def summarize(diagnoses, restarts, timing):
    check_schedule(diagnoses, restarts)
    rows = {arm: {"clean": [], "pushed": []} for arm in ARMS}
    for i, (before, after) in enumerate(zip(diagnoses, timing, strict=True)):
        require(all(before[k] == after[k] for k in before if k not in ARMS), "changed case")
        reference = after["stock"]
        require(finite(reference) and reference > 0, "invalid stock distance")
        require(reference == timing[i - i % 6]["stock"], "changed reference within start")
        setting = "pushed" if before["push"] else "clean"
        kind = before["fault"].split()[0]
        for arm in ARMS:
            values = outcomes(before[arm], after[arm], reference, before["push"])
            rows[arm][setting].append(dict(values, kind=kind))
    draws = np.random.default_rng(0).choice(60, (RESAMPLES, 60))
    report = {"manuals": 60, "samples": 3, "seed": 0, "resamples": RESAMPLES, "unit": "manual"}
    for arm, settings in rows.items():
        report[arm] = {}
        for setting, attempts in settings.items():
            summary = group(attempts, draws)
            summary["by_fault"] = {k: group([r for r in attempts if r["kind"] == k]) for k in FAULTS}
            report[arm][setting] = summary
    report["primary"] = report["trained"]["clean"]["weights_200ms"]["vs_signals"]["fall_reduction"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    files = ["diagnoses.jsonl", "restarts.jsonl", "timing.jsonl"]
    logs = [list(map(json.loads, (directory / name).read_text().splitlines())) for name in files]
    print(json.dumps(summarize(*logs), indent=2, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
