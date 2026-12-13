"""Healthy G1 negative control with one lateral pelvis force and the frozen no-alert monitors."""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import confirmation
import mujoco
import numpy as np
import replay
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import DECIMATION, FALL_HEIGHT, SIM_DT, rollout_controller
from monitor_eval import wilson

logger = logging.getLogger(__name__)
RATE = 50
DURATION = 5
TICKS = RATE * DURATION
WIDTH = 5
ARMS = ("immediate", "confirm")
DOSES = (0.0, 0.2, 0.4)
PHASES = ("before", "onset", "during", "after")


def schedule():
    rng = np.random.default_rng(480271)
    slots = rng.permutation(np.arange(40, 160))
    direction = np.concatenate([rng.permutation(np.repeat([-1, 1], 10)) for _ in range(6)])
    return [(1146000 + i, int(t), int(direction[t - 40])) for i, t in enumerate(slots)]


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def simulate(scene, weights, seed, onset, force, call=None):
    """Force interval [onset, onset + 5). The onset observation still precedes any force."""
    pelvis = scene.body("pelvis").id
    interface = Interface()
    motor, sensor = replay._signs("healthy")
    states, samples, pulse = [], [], []
    tick = 0
    applied = fallen = None

    def read(data, action, t):
        nonlocal tick, applied, fallen, motor, sensor
        tick += 1
        if data.qpos[2] < FALL_HEIGHT and fallen is None:
            fallen = tick
        # Integrate the force actually present during the interval just completed.
        wrench = data.xfrc_applied
        y = float(wrench[pelvis, 1])
        if np.count_nonzero(wrench) != int(y != 0):
            raise ValueError("unexpected force or torque")
        if y:
            pulse.append((tick, y))
        wrench.fill(0)
        if onset <= tick < onset + WIDTH and (fallen is None or fallen > onset):
            wrench[pelvis, 1] = force
        states.append(np.concatenate([data.qpos, data.qvel, action]))
        if call is not None and tick == call[0] + 1 and fallen is None:
            motor, sensor = replay._signs(call[1])
            applied = tick
        q, v = data.qpos[7:], data.qvel[6:] * sensor
        samples.append([q - DEFAULT, v])
        return observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)

    def write(action):
        samples[-1].append(action * ACTION_SCALE)
        return targets(interface, action * motor)

    result = rollout_controller(
        scene,
        weights,
        read,
        write,
        seed=seed,
        seconds=DURATION,
        after_fall=WIDTH / RATE,
    )
    delivered = force != 0 and (fallen is None or fallen > onset)
    expected = [(onset + n, force) for n in range(1, WIDTH + 1)] if delivered else []
    if pulse != expected:
        raise ValueError(f"wrong pulse for {seed} {pulse}")
    end = fallen or TICKS
    history = np.asarray(states[:end])
    signals = np.asarray(samples[:end])
    if result["fell_at"] != (None if fallen is None else fallen * DECIMATION * SIM_DT):
        raise ValueError(f"fall timing mismatch at {seed}")
    if len(history) != end or not np.isfinite(history).all() or not np.isfinite(signals).all():
        raise ValueError(f"bad walk at {seed}")
    run = {
        "distance": float(history[-1, 0] - scene.qpos0[0]),
        "fall": fallen,
        "applied": applied,
        "force_steps": len(pulse) * DECIMATION,
        "impulse_ns": sum(f for _, f in pulse) / RATE,
        "states_sha256": digest(history),
        "signals_sha256": digest(signals),
    }
    return run, history, signals


def observe_only(dynamics, signals):
    """Present single anonymous measurements in order. No shared views or look-ahead interface."""
    calls, attempts = confirmation.decisions(dynamics, (sample.copy() for sample in signals))
    return {name: calls[name] for name in ARMS}, attempts


def trial(scene, weights, dynamics, seed, onset, side, dose, twin):
    mass = float(mujoco.mj_getTotalmass(scene))
    force = side * dose * mass / (WIDTH / RATE)
    args = scene, weights, seed, onset, force
    raw = simulate(*args) if dose else twin
    before, states, signals = raw
    control, q0, s0 = twin
    if control["fall"] is not None or control["distance"] <= 0:
        raise ValueError(f"invalid reference at {seed}")
    if not np.array_equal(states[:onset], q0[:onset]) or not np.array_equal(signals[:onset], s0[:onset]):
        raise ValueError(f"changed before external force at {seed}")
    calls, attempts = observe_only(dynamics, signals)
    row = {
        "seed": seed,
        "onset": onset,
        "side": side,
        "dose": dose,
        "mass_kg": mass,
        "force_y_n": force,
        "stock_m": control["distance"],
        "attempts": attempts,
        "unchanged": before,
    }
    cache = {None: before}
    for arm, call in calls.items():
        if call not in cache:
            run, acted, seen = simulate(*args, call=call)
            prefix = run["applied"] or len(states)
            if not np.array_equal(acted[:prefix], states[:prefix]) or not np.array_equal(
                seen[: call[0]], signals[: call[0]]
            ):
                raise ValueError(f"changed before correction at {seed}")
            if run["applied"] is None and run != before:
                raise ValueError("an unapplied decision changed the outcome")
            cache[call] = run
        row[arm] = {
            **cache[call],
            "call": call[0] if call else None,
            "decision": call[1] if call else None,
        }
    for arm in ("unchanged", *ARMS):
        run = row[arm]
        run["ok"] = run["fall"] is None and run["distance"] >= 0.9 * control["distance"]
        if run["applied"] and run["fall"] and run["applied"] >= run["fall"]:
            raise ValueError("intervention was too late")
    return row, signals


def phase(tick, onset):
    if tick < onset:
        return "before"
    if tick == onset:
        return "onset"
    return "during" if tick <= onset + WIDTH else "after"


def timings(rows, arm, key):
    counts = Counter(phase(r[arm][key], r["onset"]) for r in rows if r[arm][key] is not None)
    return {name: counts[name] for name in PHASES}


def upright(run, tick):
    return run["fall"] is None or run["fall"] > tick


def report(rows, twins):
    n = len(rows)
    ref = [r["unchanged"] for r in rows]
    summary = {
        "n": n,
        "upright_onset": sum(upright(r["unchanged"], r["onset"]) for r in rows),
        "upright_pulse_end": sum(upright(r["unchanged"], r["onset"] + WIDTH) for r in rows),
        "upright_end": sum(r["fall"] is None for r in ref),
        "unchanged_falls": sum(r["fall"] is not None for r in ref),
        "unchanged_walks": sum(r["ok"] for r in ref),
        "proposals": sum(len(r["attempts"]) for r in rows),
        "repeated_proposals": sum(len(r["attempts"]) > 1 for r in rows),
        "vetoes": sum(a["support"] is not None and a["support"] <= 0 for r in rows for a in r["attempts"]),
    }
    for arm in ARMS:
        runs = [r[arm] for r in rows]
        called = sum(x["call"] is not None for x in runs)
        actions = sum(x["applied"] is not None for x in runs)
        pairs = list(zip(ref, runs, strict=True))
        info = {
            "calls": called,
            "call_ci95": wilson(called, n),
            "call_timing": timings(rows, arm, "call"),
            "actions": actions,
            "action_ci95": wilson(actions, n),
            "action_timing": timings(rows, arm, "applied"),
            "last_tick_actions": sum(x["applied"] == TICKS for x in runs),
            "calls_on_fall": sum(x["call"] is not None and x["call"] == x["fall"] for x in runs),
            "calls_before_fall": sum(
                x["call"] is not None and x["fall"] is not None and x["call"] < x["fall"] for x in runs
            ),
            "calls_among_unassisted_survivors": sum(a["fall"] is None and b["call"] is not None for a, b in pairs),
            "falls": sum(r["fall"] is not None for r in runs),
            "walks": sum(r["ok"] for r in runs),
            "induced": sum(a["fall"] is None and b["fall"] is not None for a, b in pairs),
            "prevented": sum(a["fall"] is not None and b["fall"] is None for a, b in pairs),
            "gained": sum(not a["ok"] and b["ok"] for a, b in pairs),
            "lost": sum(a["ok"] and not b["ok"] for a, b in pairs),
        }
        for name, delta in (("onset", 0), ("pulse", WIDTH)):
            info["at_risk_after_" + name] = sum(
                upright(row["unchanged"], row["onset"] + delta)
                and (row[arm]["call"] is None or row[arm]["call"] > row["onset"] + delta)
                for row in rows
            )
        for key in ("call", "applied"):
            with_event = {r["seed"] for r in rows if r[arm][key] is not None}
            without_event = {r["seed"] for r in twins if r[arm][key] is not None}
            info[key + "_condition_only"] = len(with_event - without_event)
            info[key + "_twin_only"] = len(without_event - with_event)
        summary[arm] = info
    return summary


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    scene, weights, dynamics = confirmation.setup(args.scene)
    if scene.opt.timestep != SIM_DT or SIM_DT * DECIMATION != 1 / RATE:
        raise ValueError("wrong simulation rate")
    groups = {d: [] for d in DOSES}
    records = {}
    with (args.out / "records.jsonl").open("x") as saved:
        for i, (seed, onset, side) in enumerate(schedule(), 1):
            twin = simulate(scene, weights, seed, onset, 0.0)
            for dose in DOSES:
                row, samples = trial(scene, weights, dynamics, seed, onset, side, dose, twin)
                saved.write(json.dumps(row, allow_nan=False) + "\n")
                groups[dose].append(row)
                records[f"{seed}_{dose}"] = samples
            if i % 20 == 0:
                saved.flush()
                logger.info("%d of 120 matched triplets", i)
    np.savez_compressed(args.out / "signals.npz", **records)
    result = {str(d): report(group, groups[0.0]) for d, group in groups.items()}
    with (args.out / "summary.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
