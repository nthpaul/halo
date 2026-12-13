"""Measure unnecessary interventions on longer healthy G1 walks at three commanded speeds."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import monitor_eval as protocol
import numpy as np
import replay
from g1_interface import ACTION_SCALE, CMD_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import FALL_HEIGHT, rollout_controller
from response_eval import CALIBRATION, calibration_walk
from response_model import RATE_HZ, ResponseMonitor, fit
from walking import load_scene

logger = logging.getLogger(__name__)
SPEEDS = (0.5, 0.25, 0.75)
STARTS = range(982000, 982120)
SECONDS = 60


def set_speed(obs, speed):
    """Set the forward command in the stock policy observation, leaving the measurements unchanged."""
    obs[6] = speed * CMD_SCALE[0]


def simulate(model, weights, seed, speed, seconds, *, solver=None, correction=None):
    interface = Interface()
    tick = 0
    decision = called = applied = None
    samples = []
    states = []
    motor, sensor = replay._signs("healthy")

    def read(data, action, t):
        nonlocal tick, applied, motor, sensor
        tick += 1
        states.append(np.concatenate((data.qpos, data.qvel, action)))
        if correction is not None and tick == correction[0] + 1 and data.qpos[2] >= FALL_HEIGHT:
            motor, sensor = replay._signs(correction[1])
            applied = tick
        q, v = data.qpos[7:], data.qvel[6:] * sensor
        if solver is not None and decision is None:
            samples.append(np.stack([q - DEFAULT, v, np.zeros_like(action)]))
        obs = observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)
        set_speed(obs, speed)
        return obs

    def write(action):
        nonlocal decision, called
        if solver is not None and decision is None:
            samples[-1][2] = action * ACTION_SCALE
            decision = solver.observe(samples[-1])
            if decision is not None:
                called = tick
        return targets(interface, action * motor)

    result = rollout_controller(model, weights, read, write, seconds=seconds, seed=seed)
    if not np.isfinite(result["distance"]):
        raise FloatingPointError(f"unstable simulation at {seed}")
    measurement = {"distance": result["distance"], "fell_at": result["fell_at"], "elapsed": tick / RATE_HZ}
    return measurement, np.array(states), np.array(samples), decision, called, applied


def trial(model, weights, seed, speed, solver, seconds=SECONDS):
    """Replay the correction only if triggered, checking all physical states through the intervention."""
    before, states, samples, decision, called, _ = simulate(model, weights, seed, speed, seconds, solver=solver)
    after = before
    applied = None
    if called is not None:
        after, new_states, _, _, _, applied = simulate(
            model, weights, seed, speed, seconds, correction=(called, decision)
        )
        prefix = applied or len(states)
        if not np.array_equal(states[:prefix], new_states[:prefix]) or (applied is None and before != after):
            raise ValueError(f"walks differ before correction at seed {seed}")
    return {
        "seed": seed,
        "speed": speed,
        "before": before,
        "after": after,
        "decision": decision,
        "called": called,
        "applied": applied,
        "samples": len(samples),
        "sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
    }


def summary(rows):
    calls = [r["called"] for r in rows if r["called"] is not None]
    return {
        "n": len(rows),
        "called": len(calls),
        "in_first_five_seconds": sum(t <= 5 * RATE_HZ for t in calls),
        "applied": sum(r["applied"] is not None for r in rows),
        "exposure_seconds": sum(r["before"]["elapsed"] for r in rows),
        "baseline_falls": sum(r["before"]["fell_at"] is not None for r in rows),
        "monitored_falls": sum(r["after"]["fell_at"] is not None for r in rows),
        "induced_falls": sum(r["before"]["fell_at"] is None and r["after"]["fell_at"] is not None for r in rows),
        "avoided_falls": sum(r["before"]["fell_at"] is not None and r["after"]["fell_at"] is None for r in rows),
        "ci95_false_call_rate": protocol.wilson(len(calls), len(rows)),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    model = load_scene(args.scene)
    with np.load(replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as file:
        weights = dict(file)
    dynamics = fit([calibration_walk(model, weights, seed) for seed in CALIBRATION])
    report = {}
    with (args.out / "records.jsonl").open("x") as file:
        for speed in SPEEDS:
            rows = []
            for seed in STARTS:
                result = trial(model, weights, seed, speed, ResponseMonitor(dynamics))
                rows.append(result)
                file.write(json.dumps(result, allow_nan=False) + "\n")
                if len(rows) % 20 == 0:
                    file.flush()
                    logger.info("speed %s m/s, %d of %d", speed, len(rows), len(STARTS))
            report[str(speed)] = summary(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
