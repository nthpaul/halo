"""What happens if a perfect converter forgets to translate the previous motor command?"""

import argparse
import json
from pathlib import Path

import numpy as np
import walking
from walking import surgery_hw as hw


def forget_units(weights, fixed, item):
    """Keep the new location of the block, but read its values in the original order and units."""
    key = hw.input_key(weights)
    matrix = fixed[key].copy()
    matrix[:, item.target.slices()["last_action"]] = weights[key][:, item.source.slices()["last_action"]]
    return {**fixed, key: matrix}


def first_action_gap(item, fixed, partial):
    """Compare the two policies at the first observation of every scoring trajectory."""
    gaps = []
    last = np.zeros(len(item.target.joints))
    for sequence in hw.trajectories(item):
        x = hw.observe_hw(item.target, sequence[0], last, walking.HW_EXTRA)
        outputs = [hw.forward(w, x[None], None)[0][0] for w in (fixed, partial)]
        a, b = (hw.targets_hw(item.target, y) for y in outputs)
        gaps.append(float(np.max(np.abs(a - b))))
    return max(gaps)


def trials(scene, item):
    weights = item.weights()
    fixed = hw.reference_edit(weights, item)
    partial = forget_units(weights, fixed, item)
    gap = first_action_gap(item, fixed, partial)
    if not gap < 1e-12:
        raise ValueError(f"first command changed on {item.item_id}")
    for arm, edit in (("reference", fixed), ("without_history_conversion", partial)):
        score, error = item.score(edit, weights)
        if error or not np.isfinite(score):
            raise ValueError(f"invalid score on {item.item_id}")
        for seed in walking.SEEDS:
            outcome = walking.rollout_controller(
                scene,
                edit,
                walking.hardware_observer(item.target),
                lambda action: hw.targets_hw(item.target, action),
                seconds=walking.DURATION,
                seed=seed,
            )
            if not np.isfinite(outcome["distance"]):
                raise ValueError(f"nonfinite distance on {item.item_id}")
            yield {
                "item_id": item.item_id,
                "seed": seed,
                "arm": arm,
                "first_gap_rad": gap,
                "score": score,
                **outcome,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    scene = walking.load_scene(args.scene)
    with args.out.open("x") as file:
        for item in walking.load_items(args.items).values():
            for row in trials(scene, item):
                file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
