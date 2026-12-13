"""Test a single decision during an interrupted G1 walk, using the recorded prefix only."""

import argparse
import logging
from pathlib import Path

import port_stats
import port_study as study


def continue_walk(scene, weights, robot, case, first):
    """Recreate the original start. Check what each reader saw before accepting a continuation."""

    def simulate(fix="healthy", ticks=0):
        return study.port_walk.record(
            scene, weights, robot, case["start"], case["fault"], fix, push=case["push"], after=ticks
        )

    try:
        run, x, u = simulate()
    except FloatingPointError:
        if first["steps"]:
            raise
        return {h: dict.fromkeys(("weights", "signals"), first["first"]) for h in ("200ms", "500ms")}
    unchanged = {k: run[k] for k in ("distance", "fell_at", "push_ticks")}
    if unchanged != first["first"] or study.trace_hash(x, u) != first["trace"]:
        raise ValueError("baseline trace does not match the diagnosis")

    answers = {}
    for horizon in ("200ms", "500ms"):
        ticks = study.WINDOWS[horizon][0]
        prefix = study.trace_hash(x[:ticks], u[:ticks])
        outcomes = {"healthy": unchanged, "invalid": unchanged}
        answers[horizon] = {}
        for method in ("weights", "signals"):
            fix = first["calls"][horizon][method]
            if len(x) <= ticks:
                # The original walk has ended. There is no next tick to change.
                answers[horizon][method] = unchanged
                continue
            if fix not in outcomes:
                try:
                    result, new_x, new_u = simulate(fix, ticks)
                except FloatingPointError:
                    outcomes[fix] = {"distance": None, "fell_at": None, "push_ticks": None}
                else:
                    if study.trace_hash(new_x[:ticks], new_u[:ticks]) != prefix:
                        raise ValueError("decision prefix changed")
                    outcomes[fix] = {k: result[k] for k in unchanged}
            answers[horizon][method] = outcomes[fix]
    return answers


def run_all(scene, items, edits, recordings, out):
    index = {item.item_id: item for item in items}
    with out.open("x") as f:
        for i, (case, first) in enumerate(zip(study.schedule(items), recordings, strict=True)):
            if any(first[k] != v for k, v in case.items()):
                raise ValueError("changed timing schedule")
            item = index[case["item_id"]]
            if i % 6 == 0:
                stock = study.rollout(scene, item.weights(), study.Interface(), seconds=5.0, seed=case["start"])
                if stock["fell_at"] is not None or not stock["distance"] > 0:
                    raise ValueError("invalid stock reference")
            row = dict(case, stock=stock["distance"])
            for arm in study.ARMS:
                install = edits[arm, case["sample"], item.item_id]
                if (install is None) != (first[arm] is None):
                    raise ValueError("missing installation mismatch")
                if install is None:
                    row[arm] = None
                    continue
                weights, digest = install
                if digest != first[arm]["archive"]:
                    raise ValueError("different edited weights")
                row[arm] = continue_walk(scene, weights, item.target, case, first[arm])
            study.save_row(f, row, i)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trial", "log", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    recordings = study.read_rows(args.study / "diagnoses.jsonl")
    port_stats.check_schedule(recordings, study.read_rows(args.study / "restarts.jsonl"))
    items = study.locked_items()
    edits = study.installations(args.trial, args.log, items)
    run_all(study.load_scene(args.scene), items, edits, recordings, args.out)


if __name__ == "__main__":
    main()
