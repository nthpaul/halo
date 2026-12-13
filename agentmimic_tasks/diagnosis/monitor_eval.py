"""Prospective no-alert G1 monitor comparison using Unitree's scene and MuJoCo 3.3.7.

python agentmimic_tasks/diagnosis/monitor_eval.py --scene <scene.xml> --out <new_directory>
The solver in monitor.py is called with a single (3, 12) array until it returns a diagnosis.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import live
import numpy as np
import replay
from diagnose import HEALTHY, NAMES
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import FALL_HEIGHT, rollout_controller
from monitor import Monitor
from walking import load_scene

logger = logging.getLogger(__name__)
TICK_MS = round(1000 * replay.PERIOD)


def fresh_cases():
    """One trial per 20 ms slot in each class. Only the simulator gets this schedule."""
    rng = np.random.default_rng(605371)
    pairs = []
    for kind in ("motor", "sensor", HEALTHY):
        joints = list(NAMES) * 10
        rng.shuffle(joints)
        for tick, joint in enumerate(joints, 40):
            pairs.append((HEALTHY if kind == HEALTHY else f"{kind} {joint}", tick))
    rng.shuffle(pairs)
    return [(label, 2026121200 + i, tick) for i, (label, tick) in enumerate(pairs)]


def manifest():
    return "".join(
        json.dumps({"label": label, "seed": seed, "onset_step": step}) + "\n" for label, seed, step in fresh_cases()
    )


def walk(model, weights, seed, onset, fault, solver):
    """A decision changes a sign on the next tick, including when it precedes the injected fault."""
    interface = Interface()
    motor, sensor = replay._signs(fault)
    fix_motor, fix_sensor = replay._signs(HEALTHY)
    samples, states = [], []
    step = 0
    decision = call = applied = None

    def read(data, action, t):
        nonlocal step, fix_motor, fix_sensor, applied
        step += 1
        states.append(np.concatenate((data.qpos, data.qvel, action)))
        if call is not None and step == call + 1 and data.qpos[2] >= FALL_HEIGHT:
            fix_motor, fix_sensor = replay._signs(decision)
            applied = step
        q, v = data.qpos[7:], data.qvel[6:] * fix_sensor
        if step >= onset:
            v *= sensor
        if solver is not None and decision is None:
            samples.append(np.stack((q - DEFAULT, v, np.zeros_like(action))))
        return observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)

    def write(action):
        nonlocal decision, call
        if solver is not None and decision is None:
            samples[-1][2] = action * ACTION_SCALE
            decision = solver.observe(samples[-1])
            if decision is not None:
                call = step
        command = action * fix_motor
        if step >= onset:
            command *= motor
        return targets(interface, command)

    result = rollout_controller(model, weights, read, write, seconds=replay.SECONDS, seed=seed)
    if not np.isfinite(result["distance"]):
        raise ValueError(f"unstable run {seed}")
    if solver is not None:
        result.update(decision=decision, call_step=call, applied_step=applied)
    return result, np.asarray(samples), np.asarray(states)


def classify(label, onset, guess, call, applied):
    if label == HEALTHY:
        return "quiet" if call is None else "false_alarm"
    if call is None:
        return "missed"
    # A reversed sensor is visible immediately. A motor first affects motion on the following tick.
    if call < onset + int(label.startswith("motor ")):
        return "early"
    if guess != label:
        return "wrong"
    if applied is None or (applied - onset) * TICK_MS > 340:
        return "late"
    return "timely"


def trial(model, weights, case):
    label, seed, onset = case
    before, _, unmodified = walk(model, weights, seed, onset, label, None)
    after, stream, monitored = walk(model, weights, seed, onset, label, Monitor())
    # The privileged arm knows both the injected sign and when it changes.
    stock, _ = replay.walk(model, weights, seed, onset, HEALTHY)
    known, _ = replay.walk(model, weights, seed, onset, label, label)
    if stock["fell_at"] is not None or stock["distance"] <= 0 or known != stock:
        raise ValueError(f"invalid reference {seed}")
    prefix = after["applied_step"] or len(monitored)
    if not np.array_equal(unmodified[:prefix], monitored[:prefix]):
        raise ValueError(f"diverged before intervention {seed}")
    for run in (before, after, known):
        run["ok"] = replay._success(run, stock)
    outcome = classify(label, onset, after["decision"], after["call_step"], after["applied_step"])
    row = {
        "seed": seed,
        "label": label,
        "onset_step": onset,
        "outcome": outcome,
        "stock_m": stock["distance"],
        "unchanged": before,
        "monitor": after,
        "known": known,
        "samples": len(stream),
        "signals_sha256": hashlib.sha256(stream.tobytes()).hexdigest(),
    }
    return row, stream


def delays(rows, field):
    ticks = [(r["monitor"][field] - r["onset_step"]) * TICK_MS for r in rows if r["monitor"][field] is not None]
    if not ticks:
        return {"n": 0}
    values = np.percentile(ticks, [0, 25, 50, 75, 90, 100]).tolist()
    return {"n": len(ticks), **dict(zip(("min", "p25", "median", "p75", "p90", "max"), values, strict=True))}


def counts(rows):
    categories = Counter(r["outcome"] for r in rows)
    return {
        "n": len(rows),
        "exact": categories["quiet"] + categories["timely"] + categories["late"],
        "diagnoses": categories,
        "unchanged": {
            "falls": sum(r["unchanged"]["fell_at"] is not None for r in rows),
            "walks": sum(r["unchanged"]["ok"] for r in rows),
        },
        **{arm: live.compare([r["unchanged"] for r in rows], [r[arm] for r in rows]) for arm in ("monitor", "known")},
    }


def wilson(success, total):
    z = 1.959963984540054
    p = success / total
    center = p + z * z / (2 * total)
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
    return [(center - margin) / (1 + z * z / total), (center + margin) / (1 + z * z / total)]


def intervals(rows):
    """Resample complete paired runs within each fault label and the healthy class."""
    rng = np.random.default_rng(0)
    totals = np.zeros((10000, 2))
    for label in sorted({r["label"] for r in rows}):
        differences = []
        for r in rows:
            if r["label"] == label:
                a, b = r["unchanged"], r["monitor"]
                differences.append(
                    [int(b["ok"]) - int(a["ok"]), int(b["fell_at"] is not None) - int(a["fell_at"] is not None)]
                )
        idx = rng.integers(len(differences), size=(len(totals), len(differences)))
        totals += np.asarray(differences)[idx].sum(axis=1)
    low, high = np.percentile(totals / len(rows), [2.5, 97.5], axis=0)
    return {"walk_rate_change": [low[0], high[0]], "fall_rate_change": [low[1], high[1]]}


def summary(rows):
    result = counts(rows)
    by_kind = {
        kind: counts([r for r in rows if r["label"].split()[0] == kind]) for kind in ("motor", "sensor", HEALTHY)
    }
    result["by_kind"] = by_kind
    called = [r for r in rows if r["outcome"] in ("timely", "late", "wrong")]
    exact = [r for r in called if r["outcome"] != "wrong"]
    result["delay_ms"] = {
        "post_exposure_calls": delays(called, "call_step"),
        "post_exposure_actions": delays(called, "applied_step"),
        "exact_calls": delays(exact, "call_step"),
        "exact_actions": delays(exact, "applied_step"),
    }
    healthy = by_kind[HEALTHY]
    result["ci95"] = {
        "exact_rate": wilson(result["exact"], len(rows)),
        "healthy_false_alarm_rate": wilson(healthy["diagnoses"]["false_alarm"], healthy["n"]),
        **intervals(rows),
    }
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory")
    model = load_scene(args.scene)
    with np.load(replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as arrays:
        weights = dict(arrays)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cases.jsonl").write_text(manifest())
    rows = []
    streams = {}
    with (args.out / "records.jsonl").open("x") as file:
        for i, case in enumerate(fresh_cases(), 1):
            row, stream = trial(model, weights, case)
            streams[str(row["seed"])] = stream
            rows.append(row)
            file.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 60 == 0:
                np.savez_compressed(args.out / f"signals-{i:03d}.npz", **streams)
                streams.clear()
                file.flush()
                logger.info("Completed %s cases", i)
    (args.out / "summary.json").write_text(json.dumps(summary(rows), allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
