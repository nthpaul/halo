"""Change only the timing of three readings around a command. Refit on measured healthy speeds."""

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import confirmation
import edge_eval
import numpy as np
from edge_model import fit
from edge_sim import simulate
from response_eval import CALIBRATION

logger = logging.getLogger(__name__)
SPACINGS = (1, 4)  # physics steps of 2 ms


def starts():
    return edge_eval.schedule(seed=7531907, first_start=1377900)


def two_sided(a: int, b: int) -> float:
    """Exact paired test conditional on the discordant pairs."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / (1 << n))


def paired(near, wide):
    seeds = [r["seed"] for r in near]
    if len(seeds) != 120 or len(set(seeds)) != 120 or seeds != [r["seed"] for r in wide]:
        raise ValueError("expected the same 120 starts in order")
    changes = []
    actions = 0
    for a, b in zip(near, wide, strict=True):
        changes.append((b["edge"]["fall"] is not None) - (a["edge"]["fall"] is not None))
        actions += (b["edge"]["applied"] is not None) - (a["edge"]["applied"] is not None)
    draws = np.random.default_rng(0).choice(changes, size=(10000, len(changes)))
    better, worse = changes.count(-1), changes.count(1)
    return {
        "falls_at_2ms_only": better,
        "falls_at_8ms_only": worse,
        "fall_difference": sum(changes) / len(changes),
        "fall_difference_interval": np.quantile(draws.mean(axis=1), (0.025, 0.975)).tolist(),
        "action_difference": actions / len(changes),
        "p_two_sided": two_sided(better, worse),
    }


def measured_models(scene, weights, step):
    readings = defaultdict(list)
    for seed in CALIBRATION:
        run, _, signals, edges = simulate(scene, weights, seed, jitter=True, spacing=step)
        if run["fall"] is not None or len(edges) != 249:
            raise ValueError("incomplete healthy calibration")
        for noise in edge_eval.NOISE:
            _, speed = edge_eval.noisy(signals, edges, seed, noise)
            readings[noise].append(speed)
    # Only the data generator gets a noise level. The predictor learns the covariance from measurements.
    return {noise: fit(walks) for noise, walks in readings.items()}


def compare(scene, weights, low, fitted, plan, *, conditions=edge_eval.CONDITIONS):
    series = [
        edge_eval.evaluate(scene, weights, low, fitted[step], plan, spacing=step, conditions=conditions)
        for step in SPACINGS
    ]
    shared = (
        "condition",
        "sigma",
        "seed",
        "motor",
        "onset",
        "force",
        "bump_step",
        "stock_m",
        "low_sha256",
        "unchanged",
        "immediate",
        "confirm",
    )
    for a, b in zip(*series, strict=True):
        if any(a[k] != b[k] for k in shared):
            raise ValueError("spacing altered a control")
        if a["high_sha256"] == b["high_sha256"]:
            raise ValueError("timing did not change any readings")
        yield {
            **{k: a[k] for k in shared},
            "two": a["edge"],
            "eight": b["edge"],
            "two_sha256": a["high_sha256"],
            "eight_sha256": b["high_sha256"],
        }


def summary(rows):
    near, wide = [[{**r, "edge": r[label]} for r in rows] for label in ("two", "eight")]
    first = edge_eval.summarize(near)
    second = edge_eval.summarize(wide)
    return {
        "n": len(rows),
        "unchanged_falls": first["unchanged_falls"],
        "unchanged_walks": first["unchanged_walks"],
        "immediate": first["immediate"],
        "confirm": first["confirm"],
        "two": first["edge"],
        "eight": second["edge"],
        "paired": paired(near, wide),
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    scene, weights, low = confirmation.setup(args.scene)
    fitted = {step: measured_models(scene, weights, step) for step in SPACINGS}
    groups = defaultdict(list)
    with (args.out / "records.jsonl").open("x") as stream:
        for i, plan in enumerate(starts(), 1):
            for row in compare(scene, weights, low, fitted, plan):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                groups[f"{row['condition']}_{row['sigma']}"].append(row)
            if i % 10 == 0:
                stream.flush()
                logger.info("Completed %d of 120 starts", i)
    if len(groups) != len(edge_eval.NOISE) * len(edge_eval.CONDITIONS):
        raise ValueError("incomplete conditions")
    report = {k: summary(rows) for k, rows in groups.items()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
