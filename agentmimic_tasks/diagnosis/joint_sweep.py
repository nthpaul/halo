"""Compare two sampling times on the same starting state with each possible motor reversed."""

import argparse
import json
import logging
from pathlib import Path

import confirmation
import numpy as np
import spacing
from diagnose import NAMES

logger = logging.getLogger(__name__)
NOISE = 0.05
N_STARTS = 60


def plans():
    rng = np.random.default_rng(9371811)
    times = rng.permutation(np.arange(40, 160, 2) + rng.integers(0, 2, N_STARTS))
    for seed, tick in enumerate(times.tolist(), 1599000):
        for motor in range(len(NAMES)):
            for side in (-1, 1):
                yield seed, motor, tick, 10 * tick + 1, side


def calibrate(scene, weights):
    return {step: {NOISE: spacing.measured_models(scene, weights, step)[NOISE]} for step in spacing.SPACINGS}


def one(scene, weights, low, fitted, plan):
    (row,) = spacing.compare(scene, weights, low, fitted, plan, conditions=("synchronized",))
    return row


def counts(rows):
    out = {"trials": len(rows), "unchanged_falls": sum(r["unchanged"]["fall"] is not None for r in rows)}
    for key in ("immediate", "confirm", "two", "eight"):
        out[key] = {
            "falls": sum(r[key]["fall"] is not None for r in rows),
            "walks": sum(r[key]["ok"] for r in rows),
            "actions": sum(r[key]["applied"] is not None for r in rows),
            "rescues": sum(r["unchanged"]["fall"] is not None and r[key]["fall"] is None for r in rows),
            "harms": sum(r["unchanged"]["fall"] is None and r[key]["fall"] is not None for r in rows),
        }
    out["falls_at_2ms_only"] = sum(r["two"]["fall"] is not None and r["eight"]["fall"] is None for r in rows)
    out["falls_at_8ms_only"] = sum(r["two"]["fall"] is None and r["eight"]["fall"] is not None for r in rows)
    return out


def report(rows):
    changes = []
    for row, plan in zip(rows, plans(), strict=True):
        seed, motor, tick, _, side = plan
        if (
            row["seed"] != seed
            or row["motor"] != motor
            or row["onset"] != tick
            or row["sigma"] != NOISE
            or row["condition"] != "synchronized"
            or not row["force"] * side > 0
        ):
            raise ValueError("schedule mismatch")
        changes.append((row["two"]["fall"] is not None) - (row["eight"]["fall"] is not None))

    # First average the two push directions. The resampling unit is the complete starting state.
    motor_effects = np.array(changes).reshape(N_STARTS, len(NAMES), 2).mean(axis=2)
    right = NAMES.index("right_hip_roll")
    left = NAMES.index("left_hip_roll")
    draw = np.random.default_rng(0).integers(0, N_STARTS, size=(10000, N_STARTS))

    def estimate(values):
        return {
            "mean": float(values.mean()),
            "interval": np.quantile(values[draw].mean(axis=1), (0.025, 0.975)).tolist(),
        }

    return {
        "starts": N_STARTS,
        "all": counts(rows),
        "joint": {name: counts([r for r in rows if r["motor"] == i]) for i, name in enumerate(NAMES)},
        "effects": {
            "all": estimate(motor_effects.mean(axis=1)),
            "right_minus_others": estimate(
                motor_effects[:, right] - np.delete(motor_effects, right, axis=1).mean(axis=1)
            ),
            "right_minus_left": estimate(motor_effects[:, right] - motor_effects[:, left]),
        },
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    scene, weights, low = confirmation.setup(args.scene)
    fitted = calibrate(scene, weights)
    rows = []
    with (args.out / "records.jsonl").open("x") as stream:
        for plan in plans():
            row = one(scene, weights, low, fitted, plan)
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            if len(rows) % 120 == 0:
                stream.flush()
                logger.info("Completed %d of %d starts", len(rows) // (2 * len(NAMES)), N_STARTS)
    (args.out / "summary.json").write_text(json.dumps(report(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
