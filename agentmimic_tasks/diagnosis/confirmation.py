"""Compare immediate intervention, waiting, and checking four more measurements on the same G1 starts."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path

import live
import numpy as np
import replay
from diagnose import HEALTHY, NAMES
from endurance import set_speed
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import FALL_HEIGHT, rollout_controller
from monitor_eval import wilson
from response_eval import CALIBRATION, calibration_walk
from response_model import DRIFT, ResponseMonitor, evidence, fit
from walking import load_scene

logger = logging.getLogger(__name__)
ARMS = ("immediate", "wait", "confirm")


def decisions(model, samples):
    """Read the untreated recording once, in order. Each arm can authorize a single intervention."""
    calls = dict.fromkeys(ARMS)
    attempts = []
    monitor = ResponseMonitor(model)
    previous = suspect = None
    for tick, sample in enumerate(samples, start=1):
        if suspect is None:
            label = monitor.observe(sample)
            if label is None:
                continue
            attempts.append({"step": tick, "label": label, "support": None})
            if len(attempts) == 1:
                calls["immediate"] = tick, label
            if label.startswith("sensor "):
                calls["confirm"] = tick, label
                if len(attempts) == 1:
                    calls["wait"] = tick, label
                break
            suspect = NAMES.index(label.split()[1])
            support = 0.0
            previous = None
            continue
        if previous is not None:
            support += float(evidence(model, previous, sample)[suspect]) - DRIFT
        previous = sample
        # The four new transitions start one tick after the initial proposal.
        if tick == attempts[-1]["step"] + 5:
            if not np.isfinite(support):
                raise ValueError("invalid support for confirmation")
            attempts[-1]["support"] = support
            if len(attempts) == 1:
                calls["wait"] = tick, label
            if support > 0:
                calls["confirm"] = tick, label
                break
            # A veto discards the old evidence. The current observation starts a fresh history.
            suspect = None
            monitor = ResponseMonitor(model)
            monitor.observe(sample)
    return calls, attempts


def schedule():
    """Repeat each start at three speeds. Reuse a subset of healthy starts for the motor faults."""
    rng = np.random.default_rng(419278)
    names = rng.permutation(list(NAMES) * 30)
    times = rng.permutation(list(range(1, 121)) * 3)
    for i in range(1800):
        for speed in (0.25, 0.5, 0.75):
            yield 1025000 + i, speed, HEALTHY, 251
            if i < len(times):
                yield 1025000 + i, speed, f"motor {names[i]}", int(times[i])


def simulate(scene, weights, seed, speed, label, onset, call=None):
    """Apply a recorded decision only on the tick after its last observation."""
    interface = Interface()
    motor, _ = replay._signs(label)
    fix_motor, fix_sensor = replay._signs(HEALTHY)
    states, samples = [], []
    applied = None

    def read(data, action, t):
        nonlocal fix_motor, fix_sensor, applied
        states.append(np.concatenate((data.qpos, data.qvel, action)))
        if call and len(states) == call[0] + 1 and data.qpos[2] >= FALL_HEIGHT:
            fix_motor, fix_sensor = replay._signs(call[1])
            applied = len(states)
        q, v = data.qpos[7:], data.qvel[6:] * fix_sensor
        samples.append([q - DEFAULT, v])
        obs = observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)
        set_speed(obs, speed)
        return obs

    def write(action):
        samples[-1].append(action * ACTION_SCALE)
        command = action * fix_motor
        if len(states) >= onset:
            command *= motor
        return targets(interface, command)

    if label != HEALTHY and not label.startswith("motor "):
        raise ValueError("this study injects motor errors only")
    run = rollout_controller(scene, weights, read, write, seed=seed, seconds=replay.SECONDS)
    if not np.isfinite(run["distance"]):
        raise ValueError(f"nonfinite result at {seed}")
    return {**run, "applied": applied}, np.asarray(states), np.asarray(samples)


def trial(scene, weights, dynamics, seed, speed, label, onset, stock=None):
    args = (scene, weights, seed, speed, label, onset)
    before, states, samples = simulate(*args)
    if stock is None:
        stock = before if label == HEALTHY else simulate(scene, weights, seed, speed, HEALTHY, 251)[0]
    if stock["fell_at"] is not None or stock["distance"] <= 0:
        raise ValueError(f"invalid healthy reference at {seed}")
    before["ok"] = replay._success(before, stock)
    calls, attempts = decisions(dynamics, samples)
    row = {
        "seed": seed,
        "speed": speed,
        "label": label,
        "onset": onset,
        "stock_m": stock["distance"],
        "signals_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        "attempts": attempts,
        "unchanged": before,
    }
    cache = {None: before}
    for arm, call in calls.items():
        if call not in cache:
            run, acted, observed = simulate(*args, call=call)
            prefix = run["applied"] or len(states)
            if not np.array_equal(acted[:prefix], states[:prefix]) or not np.array_equal(
                observed[: call[0]], samples[: call[0]]
            ):
                raise ValueError(f"diverged before intervention at {seed}")
            run["ok"] = replay._success(run, stock)
            cache[call] = run
        row[arm] = {**cache[call], "call": call[0] if call else None, "decision": call[1] if call else None}
    return row


def summary(rows):
    before = [r["unchanged"] for r in rows]
    immediate = [r["immediate"] for r in rows]
    result = {
        "n": len(rows),
        "unchanged_falls": sum(r["fell_at"] is not None for r in before),
        "unchanged_walks": sum(r["ok"] for r in before),
        "rejected_at_least_once": sum(
            any(a["support"] is not None and a["support"] <= 0 for a in r["attempts"]) for r in rows
        ),
    }
    for arm in ARMS:
        runs = [r[arm] for r in rows]
        calls = sum(run["call"] is not None for run in runs)
        result[arm] = {
            "calls": calls,
            "call_interval": wilson(calls, len(rows)),
            "actions": sum(run["applied"] is not None for run in runs),
            "correct_repairs": sum(
                r[arm]["decision"] == r["label"] and r[arm]["call"] > r["onset"] and r[arm]["applied"] is not None
                for r in rows
            ),
            "versus_unchanged": live.compare(before, runs),
            "versus_immediate": live.compare(immediate, runs),
        }
    return result


def setup(path):
    scene = load_scene(path)
    with np.load(replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as file:
        weights = dict(file)
    dynamics = fit([calibration_walk(scene, weights, s) for s in CALIBRATION])
    return scene, weights, dynamics


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    environment = setup(args.scene)
    groups = defaultdict(list)
    controls = {}
    with (args.out / "records.jsonl").open("x") as stream:
        for i, (seed, speed, label, onset) in enumerate(schedule(), 1):
            key = seed, speed
            healthy = label == HEALTHY
            stock = None if healthy else controls[key]
            row = trial(*environment, seed, speed, label, onset, stock)
            if healthy:
                controls[key] = row["unchanged"]
            groups[f"{'healthy' if healthy else 'motor'}_{speed}"].append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 120 == 0:
                stream.flush()
                logger.info("Completed %d of 6480", i)
    report = {k: summary(v) for k, v in groups.items()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
