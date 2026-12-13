"""Measure how many motor specifications a full-size controller shares with its closest training manual.

This measures similarity in one part of the hardware, not in all text. The instructions and source conventions
are deliberately shared. Each row contains the names and directions of the joints driven by a motor, its gear
ratio and its encoder resolution. Ignore port order, motor IDs, coefficient magnitudes, offsets and all gains.
"""

import argparse
import json
from collections import Counter

from surgery_hw import HwItem, HwRobot
from surgery_hw_prompt import render
from teach_edits import source_items
from transfer import ITEM_SEED, problems


def motor_rows(robot: HwRobot) -> Counter:
    rows = Counter()
    for axes, gear, counts in zip(robot.coupling, robot.gear, robot.counts_per_rev, strict=True):
        directions = tuple(sorted((j, v > 0) for j, v in zip(robot.joints, axes, strict=True) if v))
        rows[directions, gear, counts] += 1
    return rows


def overlap(train: list[HwItem], evaluation: list[HwItem]) -> dict:
    if not train or not evaluation:
        raise ValueError("empty split")
    all_items = train + evaluation
    if len({it.item_id for it in all_items}) != len(all_items) or len({render(it) for it in all_items}) != len(
        all_items
    ):
        raise ValueError("duplicate item ID or rendered question")
    examples = [motor_rows(it.target) for it in train]
    nearest = {}
    for it in evaluation:
        query = motor_rows(it.target)
        nearest[it.item_id] = max((query & example).total() for example in examples)
    return {
        "training_items": len(train),
        "training_widths": dict(Counter(len(it.target.motors) for it in train)),
        "evaluation_items": len(evaluation),
        "evaluation_widths": dict(Counter(len(it.target.motors) for it in evaluation)),
        "nearest_training_rows": dict(Counter(nearest.values())),
        "nearest": nearest,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--item-seed", type=int, default=ITEM_SEED)
    args = parser.parse_args()
    result = overlap(source_items(args.extended), problems(args.item_seed))
    print(json.dumps(result, indent=2, sort_keys=True))  # noqa: T201
