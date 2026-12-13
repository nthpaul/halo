"""Does the target change predict the immediate motor response under an external disturbance?"""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import confirmation
import mujoco
import numpy as np
from diagnose import NAMES
from edge_model import EdgeMonitor, fit
from edge_sim import simulate
from monitor_eval import wilson
from response_eval import CALIBRATION

logger = logging.getLogger(__name__)
CONDITIONS = ("healthy", "bump", "motor", "both", "synchronized")
ARMS = ("immediate", "confirm", "edge")
NOISE = (0.0, 0.01, 0.05)


def schedule(seed=751901, first_start=1254000):
    rng = np.random.default_rng(seed)
    motors = rng.permutation(list(range(len(NAMES))) * 10)
    onsets = rng.permutation(np.arange(40, 160))
    bumps = rng.permutation(np.arange(40, 160)) * 10 + rng.integers(1, 11, 120)
    signs = rng.permutation(np.repeat([-1, 1], 60))
    for i, (motor, onset, bump, sign) in enumerate(zip(motors, onsets, bumps, signs, strict=True)):
        yield first_start + i, int(motor), int(onset), int(bump), int(sign)


def noisy(samples, edges, seed, sigma):
    """A single noisy speed reading per physical sample, shared between monitors."""
    perturb = np.random.default_rng(5000000 + seed).normal(scale=sigma, size=(len(samples), 3, 12))
    low, high = samples.copy(), edges.copy()
    low[:, 1] += perturb[:, 1]
    high[:, :3] += perturb[:-1]
    return low, high


def decisions(low_model, high_model, samples, edges):
    calls, _ = confirmation.decisions(low_model, (s.copy() for s in samples))
    high = EdgeMonitor(high_model)
    calls["edge"] = None
    for tick, sample in enumerate(edges, 1):
        motor = high.observe(sample.copy())
        if motor is not None:
            calls["edge"] = tick, f"motor {NAMES[motor]}"
            break
    return {k: calls[k] for k in ARMS}


def classify(arm, result, motor, onset):
    if motor is None or result["applied"] is None:
        return False
    first = onset if arm == "edge" else onset + 1
    return result["call"] >= first and result["decision"] == f"motor {NAMES[motor]}"


def summarize(rows):
    n = len(rows)
    base = [r["unchanged"] for r in rows]
    summary = {
        "n": n,
        "unchanged_falls": sum(r["fall"] is not None for r in base),
        "unchanged_walks": sum(r["ok"] for r in base),
    }
    for arm in ARMS:
        runs = [r[arm] for r in rows]
        actions = sum(r["applied"] is not None for r in runs)
        delays = [20 * (r[arm]["applied"] - r["onset"]) for r in rows if classify(arm, r[arm], r["motor"], r["onset"])]
        paired = list(zip(base, runs, strict=True))
        summary[arm] = {
            "calls": sum(r["call"] is not None for r in runs),
            "actions": actions,
            "action_ci95": wilson(actions, n),
            "correct": len(delays),
            "correct_ci95": wilson(len(delays), n),
            "wrong": actions - len(delays),
            "median_delay_ms": float(np.median(delays)) if delays else None,
            "falls": sum(r["fall"] is not None for r in runs),
            "walks": sum(r["ok"] for r in runs),
            "prevented": sum(a["fall"] is not None and b["fall"] is None for a, b in paired),
            "induced": sum(a["fall"] is None and b["fall"] is not None for a, b in paired),
            "gained": sum(not a["ok"] and b["ok"] for a, b in paired),
            "lost": sum(a["ok"] and not b["ok"] for a, b in paired),
        }
    return summary


def run_action(scene, weights, seed, condition, initial, call):
    before, states, samples, edges = initial
    tick, decision = call
    kind, name = decision.split()
    if kind not in ("motor", "sensor"):
        raise ValueError("unknown intervention kind")
    run, second, repeated, high = simulate(
        scene,
        weights,
        seed,
        **condition,
        call=(tick + 1, NAMES.index(name)),
        sensor_fix=kind == "sensor",
    )
    end = run["applied"] or len(states)
    if not (
        np.array_equal(states[:end], second[:end])
        and np.array_equal(samples[:tick], repeated[:tick])
        and np.array_equal(edges[:tick], high[:tick])
    ):
        raise ValueError(f"history changed before acting on start {seed}")
    if run["applied"] is None and run != before:
        raise ValueError("unapplied recommendation changed an outcome")
    return run


def evaluate(scene, weights, low, models, plan, *, spacing=1, conditions=CONDITIONS):
    seed, joint, tick, step, side = plan
    force = float(mujoco.mj_getTotalmass(scene)) * 0.4 * side / 0.1
    twin = simulate(scene, weights, seed, spacing=spacing)
    distance = twin[0]["distance"]
    if twin[0]["fall"] is not None or distance <= 0:
        raise ValueError(f"invalid stock baseline for {seed}")

    def metrics(run):
        return {**run, "ok": run["fall"] is None and run["distance"] >= 0.9 * distance}

    for name in conditions:
        if name not in CONDITIONS:
            raise ValueError("unknown event condition")
        has_motor = name in ("motor", "both", "synchronized")
        has_bump = name in ("bump", "both", "synchronized")
        onset = tick if has_motor else 251
        bump = 10 * tick + 1 if name == "synchronized" else step if has_bump else 0
        condition = {
            "motor": joint if has_motor else None,
            "onset": onset,
            "bump_step": bump,
            "force": force if has_bump else 0.0,
        }
        if spacing != 1:
            condition["spacing"] = spacing
        initial = twin if name == "healthy" else simulate(scene, weights, seed, **condition)
        before, states, samples, edges = initial
        common = min(onset, (bump - 1) // 10 if has_bump else 250)
        if not np.array_equal(twin[1][:common], states[:common]) or not np.array_equal(
            twin[2][:common], samples[:common]
        ):
            raise ValueError("state changed before first event")
        if (
            not np.isfinite(states).all()
            or not np.isfinite(edges).all()
            or not np.array_equal(samples[:-1, 1], edges[:, 1])
        ):
            raise ValueError("invalid readings")
        cache = {None: before}
        record = {
            "seed": seed,
            "condition": name,
            **condition,
            "stock_m": distance,
            "unchanged": metrics(before),
            "low_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
            "high_sha256": hashlib.sha256(edges.tobytes()).hexdigest(),
        }
        for sigma, model in models.items():
            row = {**record, "sigma": sigma}
            calls = decisions(low, model, *noisy(samples, edges, seed, sigma))
            for arm, call in calls.items():
                if call not in cache:
                    cache[call] = run_action(scene, weights, seed, condition, initial, call)
                t, decision = call or (None, None)
                row[arm] = {**metrics(cache[call]), "call": t, "decision": decision}
            yield row


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    scene, weights, low = confirmation.setup(args.scene)
    recordings = [simulate(scene, weights, seed, jitter=True)[-1] for seed in CALIBRATION]
    if not all(len(c) == 249 for c in recordings):
        raise ValueError("incomplete healthy calibration")
    models = {s: fit(recordings, s) for s in NOISE}
    groups = defaultdict(list)
    with (args.out / "records.jsonl").open("x") as stream:
        for i, plan in enumerate(schedule(), 1):
            for row in evaluate(scene, weights, low, models, plan):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                groups[f"{row['condition']}_{row['sigma']}"].append(row)
            if i % 10 == 0:
                stream.flush()
                logger.info("Completed %d of 120 starts", i)
    report = {key: summarize(rows) for key, rows in groups.items()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
