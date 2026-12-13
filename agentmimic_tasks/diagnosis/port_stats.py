"""Recount port diagnoses and new-start walks from numerical logs. No simulator or checkpoint needed."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

ARMS = ("base", "trained")
METHODS = ("weights", "signals", "manual", "fallback")
HORIZONS = ("200ms", "500ms", "end")
FAULTS = ("motor", "sensor", "healthy")
POLICIES = ("unchanged", "oracle", *METHODS)
PORTS = {f"motor {i}" for i in range(12)} | {f"sensor {i}" for i in range(50)}
VERDICTS = PORTS | {"healthy", "invalid"}
RESAMPLES = 10_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def status(run, reference=None):
    distance, fall = run["distance"], run["fell_at"]
    if distance is None and fall is None:
        return "unstable"
    require(finite(distance), "invalid distance")
    if fall is not None:
        require(finite(fall) and 0 < fall <= 5, "invalid fall time")
        return "fell"
    if reference is None:
        return "upright"
    return "walked" if distance >= 0.9 * reference else "short"


def check_trial(d, r, fault, push, stock):
    require((d is None) == (r is None), "missing only one half of an attempt")
    if d is None:
        return
    require(re.fullmatch("[0-9a-f]{64}", d["archive"]), "invalid edit digest")
    first, steps, calls = d["first"], d["steps"], d["calls"]
    unstable = status(first) == "unstable"
    require(type(steps) is int and type(first["push_ticks"]) is int, "expected whole ticks")
    if unstable:
        require(steps == 0 and d["trace"] == "", "unstable recording claims data")
    else:
        require(re.fullmatch("[0-9a-f]{64}", d["trace"]), "invalid trace digest")
        require(1 <= steps <= 250 and math.isclose(steps / 50, first["fell_at"] or 5), "inconsistent recording length")
    expected = min(5, max(0, steps - 20)) if push else 0
    require(first["push_ticks"] == expected, "inconsistent push duration")
    require(set(calls) == set(HORIZONS), "incomplete diagnosis")
    for verdicts in calls.values():
        require(set(verdicts) == set(METHODS) and set(verdicts.values()) <= VERDICTS, "invalid verdicts")
        if unstable:
            require(set(verdicts.values()) == {"invalid"}, "unstable recording produced a verdict")
        lead = verdicts["weights"]
        require(verdicts["fallback"] == (verdicts["signals"] if lead == "healthy" else lead), "wrong fallback")
    fixes = {"healthy", fault, *calls["end"].values()} - {"invalid"}
    require(set(r) == fixes, "missing or unexpected restart")
    for run in r.values():
        status(run, stock)


def check_group(ds, rs):
    """A single manual/sample has three faults, repeated under the push, on identical starts."""
    head = ds[0]
    port = head["port"]
    require(type(port) is int and 0 <= port < 12 and type(head["coupled"]) is bool, "invalid port")
    require(ds[3]["push"] in (-0.4, 0.4), "invalid push")
    sensor = ds[1]["fault"]
    require(sensor in PORTS and sensor.startswith("sensor "), "invalid sensor index")
    offset = int(sensor.split()[1]) - port
    require(0 <= offset <= 38, "sensor index incompatible with port")
    faults = (f"motor {port}", sensor, "healthy")
    stock = rs[0]["stock"]
    require(finite(stock) and stock > 0, "invalid reference")
    for j, (d, r) in enumerate(zip(ds, rs, strict=True)):
        for key in ("item_id", "sample", "start", "restart", "port", "coupled"):
            require(
                d[key] == r[key] == head[key] and type(d[key]) is type(r[key]) is type(head[key]), "unpaired metadata"
            )
        push = ds[3]["push"] if j >= 3 else 0
        fault = faults[j % 3]
        require(finite(d["push"]) and finite(r["push"]) and finite(r["stock"]), "invalid trial values")
        require(
            d["push"] == r["push"] == push and d["fault"] == r["fault"] == fault and r["stock"] == stock,
            "unpaired trial",
        )
        for arm in ARMS:
            a, b = d[arm], r[arm]
            check_trial(a, b, fault, push, stock)
            require((a is None) == (head[arm] is None), "inconsistent missing edit")
            if a is None:
                continue
            require(a["archive"] == head[arm]["archive"], "edit changed within sample")
            require(b[fault] == rs[0][arm][faults[0]], "oracle does not cancel fault")
            if j >= 3:
                clean, prior = ds[j - 3][arm], rs[j - 3][arm]
                if min(clean["steps"], a["steps"]) > 0:
                    require(a["calls"]["200ms"] == clean["calls"]["200ms"], "changed pre-push verdict")
                    if min(clean["steps"], a["steps"]) <= 20:
                        require(a == clean, "recording changed before the push")
                for fix in b.keys() & prior.keys():
                    require(b[fix] == prior[fix], "different outcome for same restart")
    return offset


def check_schedule(ds, rs):
    require(len(ds) == len(rs) == 1080, "expected 1080 paired rows")
    starts, restarts = set(), set()
    offsets = {}
    for sample in range(3):
        ports, signs = Counter(), Counter()
        for i in range(60):
            k = (sample * 60 + i) * 6
            row = ds[k]
            item = row["item_id"]
            require(type(row["sample"]) is int and row["sample"] == sample, "incorrect sample order")
            require(isinstance(item, str) and item and item == ds[i * 6]["item_id"], "incorrect manual order")
            for key, seen in (("start", starts), ("restart", restarts)):
                require(type(row[key]) is int and row[key] >= 0, "invalid start seed")
                require(row[key] not in seen, "reused start seed")
                seen.add(row[key])
            offset = check_group(ds[k : k + 6], rs[k : k + 6])
            require(offsets.setdefault(item, offset) == offset, "velocity block moved")
            ports[row["port"]] += 1
            signs[ds[k + 3]["push"]] += 1
        require(ports == dict.fromkeys(range(12), 5) and signs == {-0.4: 30, 0.4: 30}, "unbalanced assignment")
    require(len(offsets) == 60 and starts.isdisjoint(restarts), "duplicate manual or reused start")


def paired(before, after, draws):
    """The 540 rows for each model and setting are in sample, manual, fault order."""
    diff = np.asarray(after, dtype=int) - np.asarray(before, dtype=int)
    report = {
        "n": len(diff),
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
        "net": int(diff.sum()),
        "delta": float(diff.mean()) if len(diff) else None,
    }
    if draws is not None:
        by_item = diff.reshape(3, 60, 3).mean(axis=(0, 2))
        report["interval_95"] = np.percentile(by_item[draws].mean(axis=1), [2.5, 97.5]).tolist()
    return report


def attempt(d, r, arm):
    a, b = d[arm], r[arm]
    fault = d["fault"]
    row = {"kind": fault.split()[0], "fault": fault, "coupled": d["coupled"]}
    if a is None:
        return {
            **row,
            "first": "missing",
            "push_ticks": 0,
            "calls": None,
            "outcomes": dict.fromkeys(POLICIES, "missing"),
        }
    fixes = {"unchanged": "healthy", "oracle": fault, **a["calls"]["end"]}
    outcomes = {k: status(b["healthy" if fix == "invalid" else fix], r["stock"]) for k, fix in fixes.items()}
    first = a["first"]
    return {
        **row,
        "first": status(first),
        "push_ticks": first["push_ticks"],
        "calls": a["calls"],
        "outcomes": outcomes,
    }


def verdict_counts(rows, horizon, draws):
    summary = {}
    flags = {}
    for method in METHODS:
        labels = [r["calls"][horizon][method] if r["calls"] else None for r in rows]
        flags[method] = [v == r["fault"] for v, r in zip(labels, rows, strict=True)]
        summary[method] = {
            "correct": sum(flags[method]),
            "invalid": labels.count("invalid"),
            "repairs": sum(v in PORTS for v in labels),
            "false_repairs": sum(v in PORTS and v != r["fault"] for v, r in zip(labels, rows, strict=True)),
        }
    summary["weights_minus_signals"] = paired(flags["signals"], flags["weights"], draws)
    return summary


def restart_counts(rows, draws):
    outcomes = {k: [r["outcomes"][k] for r in rows] for k in POLICIES}
    walks = {k: [v == "walked" for v in runs] for k, runs in outcomes.items()}
    summary = {}
    for method, runs in outcomes.items():
        result = {
            "walks": sum(walks[method]),
            "falls": runs.count("fell"),
            "short": runs.count("short"),
            "unstable": runs.count("unstable"),
            "missing": runs.count("missing"),
        }
        for ref in ("unchanged", "signals"):
            if ref == method:
                continue
            pair = list(zip(outcomes[ref], runs, strict=True))
            result["vs_" + ref] = {
                **paired(walks[ref], walks[method], draws),
                "prevented": sum(a == "fell" and b in ("short", "walked") for a, b in pair),
                "induced": sum(a in ("short", "walked") and b == "fell" for a, b in pair),
            }
        summary[method] = result
    return summary


def group(rows, draws=None):
    return {
        "n": len(rows),
        "missing": sum(r["first"] == "missing" for r in rows),
        "unstable": sum(r["first"] == "unstable" for r in rows),
        "initial_falls": sum(r["first"] == "fell" for r in rows),
        "diagnosis": {h: verdict_counts(rows, h, draws) for h in HORIZONS},
        "restart": restart_counts(rows, draws),
    }


def breakdown(rows, draws):
    report = group(rows, draws)
    report["by_fault"] = {k: group([r for r in rows if r["kind"] == k]) for k in FAULTS}
    for name, subset in (
        ("coupled", [r for r in rows if r["coupled"] and r["kind"] != "healthy"]),
        ("fell", [r for r in rows if r["first"] == "fell"]),
    ):
        report[name] = group(subset)
        report[name]["by_fault"] = {k: group([r for r in subset if r["kind"] == k]) for k in FAULTS}
    return report


def summarize(diagnoses, restarts):
    """Analyze clean and pushed recordings separately, counting failed installations in both."""
    try:
        check_schedule(diagnoses, restarts)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("malformed paired logs") from exc
    draws = np.random.default_rng(0).choice(60, (RESAMPLES, 60))
    result = {"manuals": 60, "samples": 3, "resamples": RESAMPLES, "seed": 0, "unit": "manual"}
    for arm in ARMS:
        data = {"clean": [], "pushed": []}
        for d, r in zip(diagnoses, restarts, strict=True):
            data["pushed" if d["push"] else "clean"].append(attempt(d, r, arm))
        result[arm] = {k: breakdown(rows, draws) for k, rows in data.items()}
        result[arm]["pushed"]["push_ticks"] = {
            str(t): sum(r["push_ticks"] == t for r in data["pushed"] if r["first"] not in ("missing", "unstable"))
            for t in range(6)
        }
    result["primary"] = result["trained"]["clean"]["diagnosis"]["200ms"]["weights_minus_signals"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)

    def read(name):
        return [json.loads(line) for line in (args.directory / name).read_text().splitlines()]

    print(json.dumps(summarize(read("diagnoses.jsonl"), read("restarts.jsonl")), indent=2, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
