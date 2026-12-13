"""Reconstruct the balanced test and the separate, matched row-order comparison from compact scores."""

import argparse
import json
from pathlib import Path

import format_eval
import joint_order
import layout_challenge as layouts
import numpy as np
from read_results import analyze
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, read_rows, summarize


def balanced(rows):
    """Each manual appears in one layout. Only compare checkpoints within a group."""
    items = layouts.locked_items()
    arms = ("base", "trained")
    result = analyze(rows, items, arms, variant="mixed")
    result["layouts"] = {}
    for layout in layouts.ARMS:
        group = [row for row in rows if layouts.presentation(row["item_id"]) == layout]
        result["layouts"][layout] = {arm: summarize([r for r in group if r["arm"] == arm]) for arm in arms}
    return result


def interaction(table, lookup):
    """On identical manuals, how much does the penalty for reversing the angle rows change?"""
    items = format_eval.locked_items()
    reports = {}
    passes = {}
    for model, rows in (("table", table), ("lookup", lookup)):
        # Recount checks item, prompt, sampling seed, request seed and order in each arm.
        reports[model] = format_eval.recount(rows, items)
        passes[model] = {
            arm: np.array([r["score"] > THRESHOLD for r in rows if r["arm"] == arm], dtype=int).reshape(
                len(RUN_SEEDS), len(items)
            )
            for arm in format_eval.ARMS
        }
    changes = {}
    for layout in ("table", "sentences"):
        reversal = {key: v[layout + "_reversed"] - v[layout] for key, v in passes.items()}
        changes[layout] = paired(reversal["lookup"] - reversal["table"])
    return {"manuals": len(items), "models": reports, "change_in_reversal_effect": changes}


def order(root, index=None):
    """Check the saved numerical arrays against both predictions, including every missing edit."""
    items = format_eval.locked_items()
    rows = read_rows(root / "trials.jsonl")
    format_eval.recount(rows, items)
    cases = {it.item_id: it for it in items}
    refs = {it.item_id: joint_order.references(it) for it in items}
    batches = {arm: [] for arm in format_eval.ARMS}
    arrays = []
    for row in rows:
        path = root / row["arm"] / f"seed{row['seed']}" / "edits" / (row["item_id"] + ".npz")
        if path.exists() != (row["error"] is None):
            raise ValueError(f"weight files disagree with the trial log at {path}")
        matches = None
        if path.exists():
            correct, reverse = refs[row["item_id"]]
            edit, digest = joint_order.load(path, correct)
            item = cases[row["item_id"]]
            score, error = item.score(edit, item.weights())
            same_pass = (score > THRESHOLD) == (row["score"] > THRESHOLD)
            if error or not same_pass or not np.isclose(score, row["score"], atol=1e-7, rtol=0):
                raise ValueError(f"saved weights do not reproduce the score at {path}")
            matches = joint_order.matches(edit, correct, reverse)
            arrays.append(
                {
                    "arm": row["arm"],
                    "item_id": item.item_id,
                    "seed": row["seed"],
                    "npz_sha256": digest,
                    "score": row["score"],
                    "replayed_score": score,
                    "matches": matches,
                }
            )
        batches[row["arm"]].append({"matches": matches})
    if index is not None:
        with index.open("xb") as out:
            out.write(encode(arrays))
    return {arm: joint_order.summarize(batch) for arm, batch in batches.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="study", required=True)
    commands.add_parser("balanced").add_argument("scores", type=Path)
    weights = commands.add_parser("order")
    weights.add_argument("run", type=Path)
    weights.add_argument("--index", type=Path, help="write an index of usable edits for layout_walks.py")
    both = commands.add_parser("interaction")
    both.add_argument("table", type=Path)
    both.add_argument("lookup", type=Path)
    args = parser.parse_args()
    if args.study == "balanced":
        result = balanced(read_rows(args.scores))
    elif args.study == "order":
        result = order(args.run, args.index)
    else:
        result = interaction(read_rows(args.table), read_rows(args.lookup))
    print(json.dumps(result, indent=2, allow_nan=False))  # noqa: T201
