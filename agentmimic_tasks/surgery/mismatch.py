"""A negative control. Check whether an edit works on the next wiring of the same input width."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from surgery_hw import HwItem, obs_size
from transfer import RUN_SEEDS, THRESHOLD, read_rows


def rotate(items: list[HwItem]) -> dict[str, HwItem]:
    groups = defaultdict(list)
    for item in items:
        groups[obs_size(item.target)].append(item)
    if any(len(group) < 2 for group in groups.values()):
        raise ValueError("a width occurs only once, so this control cannot match every case")
    return {
        item.item_id: group[(index + 1) % len(group)] for group in groups.values() for index, item in enumerate(group)
    }


def control(root: Path) -> dict:
    items = [HwItem.from_dict(row) for row in read_rows(root / "items.jsonl")]
    targets = rotate(items)
    result = {}
    for arm in ("base", "trained"):
        good = wrong = valid = total = 0
        for seed in RUN_SEEDS:
            rows = read_rows(root / arm / f"seed{seed}" / "answers.jsonl")
            path = root / "weights" / arm / f"seed{seed}"
            for item, row in zip(items, rows, strict=True):
                total += 1
                if row["item_id"] != item.item_id or row["seed"] != seed:
                    raise ValueError("unexpected case order or seed")
                file = path / f"{item.item_id}.npz"
                if row["error"] is not None:
                    if row["score"] != 0.0 or file.exists():
                        raise ValueError("inconsistent failed answer")
                    continue
                valid += 1
                with np.load(file, allow_pickle=False) as data:
                    edit = dict(data)
                other = targets[item.item_id]
                original_score, error = item.score(edit, item.weights())
                if error or abs(original_score - row["score"]) > 1e-7:
                    raise ValueError(f"{item.item_id} failed to reproduce the original score")
                mismatch, error = other.score(edit, other.weights())
                if error or not np.isfinite(mismatch):
                    raise ValueError(f"{item.item_id} incompatible with {other.item_id}")
                good += int(original_score > THRESHOLD)
                wrong += int(mismatch > THRESHOLD)
        result[arm] = {"attempts": total, "valid": valid, "matched_passes": good, "mismatched_passes": wrong}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    print(json.dumps(control(parser.parse_args().out), indent=2))  # noqa: T201
