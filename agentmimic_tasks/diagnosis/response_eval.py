"""Compare two no-alert monitors on identical G1 walks, including early faults and noisy monitoring.

python agentmimic_tasks/diagnosis/response_eval.py --scene <unitree scene.xml> --out <new directory>
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import monitor_eval as protocol
import numpy as np
import replay
from diagnose import HEALTHY, NAMES
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import rollout_controller
from monitor import Monitor
from response_model import RATE_HZ, ResponseMonitor, fit
from walking import load_scene

logger = logging.getLogger(__name__)
CALIBRATION = range(36100, 36132)
JITTER_RAD = 0.03
ARMS = ("alignment", "response")
SETTINGS = ("clean", "stress")


def calibration_walk(model, weights, seed):
    """Collect nominal motion with small independent command perturbations to separate joint responses."""
    rng = np.random.default_rng(300_000 + seed)
    samples = []
    interface = Interface()

    def read(data, action, t):
        q, v = data.qpos[7:], data.qvel[6:]
        samples.append([q - DEFAULT, v.copy()])
        return observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)

    def write(action):
        command = action + JITTER_RAD * rng.normal(size=len(NAMES)) / ACTION_SCALE
        samples[-1].append(command * ACTION_SCALE)
        return targets(interface, command)

    run = rollout_controller(model, weights, read, write, seconds=replay.SECONDS, seed=seed)
    if run["fell_at"] is not None or len(samples) != RATE_HZ * replay.SECONDS:
        raise ValueError(f"incomplete calibration walk for seed {seed}")
    return np.asarray(samples)


def cases(setting: str):
    """Balance every 20 ms slot across fault types, hiding this schedule from both monitors."""
    if setting == "clean":
        seed, first, repeats = 881020, 40, 2
    elif setting == "stress":
        seed, first, repeats = 882020, 1, 1
    else:
        raise ValueError(setting)
    rng = np.random.default_rng(seed)
    pairs = []
    for kind in ("motor", "sensor", HEALTHY):
        joints = list(NAMES) * (10 * repeats)
        rng.shuffle(joints)
        for i, joint in enumerate(joints):
            label = HEALTHY if kind == HEALTHY else f"{kind} {joint}"
            pairs.append((label, first + i % 120))
    rng.shuffle(pairs)
    return [(label, seed + i, tick) for i, (label, tick) in enumerate(pairs)]


class Observer:
    """Noise corrupts only the monitor's copy, leaving the robot's control and physical state untouched."""

    def __init__(self, monitor, setting, seed):
        self.monitor = monitor
        self.rng = np.random.default_rng(seed + 440044) if setting == "stress" else None
        self.samples = []

    def observe(self, frame):
        sample = frame.copy()
        if self.rng is not None:
            sample[:2] += self.rng.normal(size=sample[:2].shape) * np.array([0.001, 0.05])[:, None]
        self.samples.append(sample)
        return self.monitor.observe(sample)


def trial(model, weights, case, setting, dynamics):
    """Require matching simulator states up to intervention and matching evidence until the first decision."""
    label, seed, onset = case
    stock, _ = replay.walk(model, weights, seed, onset, HEALTHY)
    known, _ = replay.walk(model, weights, seed, onset, label, label)
    if stock["fell_at"] is not None or stock["distance"] <= 0 or known != stock:
        raise ValueError(f"invalid reference {seed}")
    before, _, unmodified = protocol.walk(model, weights, seed, onset, label, None)
    for run in (before, known):
        run["ok"] = replay._success(run, stock)
    arms = {}
    for arm, solver in zip(ARMS, (Monitor(), ResponseMonitor(dynamics)), strict=True):
        observer = Observer(solver, setting, seed)
        after, _, states = protocol.walk(model, weights, seed, onset, label, observer)
        prefix = after["applied_step"] or len(states)
        if not np.array_equal(states[:prefix], unmodified[:prefix]):
            raise ValueError(f"diverged before correction {seed}")
        after["ok"] = replay._success(after, stock)
        outcome = protocol.classify(label, onset, after["decision"], after["call_step"], after["applied_step"])
        samples = np.asarray(observer.samples)
        row = {
            "seed": seed,
            "label": label,
            "onset_step": onset,
            "outcome": outcome,
            "stock_m": stock["distance"],
            "unchanged": before,
            "monitor": after,
            "known": known,
            "samples": len(samples),
            "signals_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        }
        arms[arm] = row, samples
    left, right = (arms[key][1] for key in ARMS)
    shared = min(len(left), len(right))
    if not np.array_equal(left[:shared], right[:shared]):
        raise ValueError(f"monitors saw different evidence {seed}")
    return arms


def save(path, data):
    with path.open("x") as dest:
        json.dump(data, dest, allow_nan=False, indent=2)
        dest.write("\n")


def compare(model, weights, out, setting, dynamics):
    all_rows = {arm: [] for arm in ARMS}
    signals = {arm: {} for arm in ARMS}
    schedule = cases(setting)
    for arm in ARMS:
        root = out / setting / arm
        root.mkdir(parents=True)
        with (root / "cases.jsonl").open("x") as f:
            for label, seed, tick in schedule:
                f.write(json.dumps({"label": label, "seed": seed, "onset_step": tick}) + "\n")
    for i, case in enumerate(schedule, 1):
        for arm, (row, samples) in trial(model, weights, case, setting, dynamics).items():
            root = out / setting / arm
            all_rows[arm].append(row)
            signals[arm][str(row["seed"])] = samples
            with (root / "records.jsonl").open("a") as dest:
                dest.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 60 == 0:
                np.savez_compressed(root / f"signals-{i:03d}.npz", **signals[arm])
                signals[arm].clear()
        if i % 60 == 0:
            logger.info("%s %s of %s paired trials", setting, i, len(schedule))
    for arm in ARMS:
        save(out / setting / arm / "summary.json", protocol.summary(all_rows[arm]))
    relative = [{**b, "unchanged": a["monitor"]} for a, b in zip(*all_rows.values(), strict=True)]
    save(
        out / setting / "comparison.json",
        {**protocol.counts(relative)["monitor"], "ci95": protocol.intervals(relative)},
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if replay.PERIOD * RATE_HZ != 1:
        raise ValueError("expected a 50 Hz controller")
    args.out.mkdir(parents=True)
    model = load_scene(args.scene)
    with np.load(replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as arrays:
        weights = dict(arrays)
    traces = [calibration_walk(model, weights, seed) for seed in CALIBRATION]
    np.savez_compressed(
        args.out / "calibration.npz", **{str(seed): trace for seed, trace in zip(CALIBRATION, traces, strict=True)}
    )
    dynamics = fit(traces)
    for setting in SETTINGS:
        compare(model, weights, args.out, setting, dynamics)


if __name__ == "__main__":
    main()
