"""Replay the first usable edit on three fresh physical starts, independent of its sampling seed.

Only structural errors can trigger a retry. Never execute an answer here. A missing edit counts
as three failed starts. A compact recount needs only the records and the task's NumPy code.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surgery"))
from compare_runs import checked_runs  # noqa: E402
from read_results import analyze, compact  # noqa: E402
from retry import choose  # noqa: E402
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, problems, read_rows  # noqa: E402

ARMS = {
    "primary": ("base", "trained"),
    "replay": ("base", "trained"),
    "notes": ("base", "trained"),
    "example": ("base",),
    "budget": ("base", "trained", "example"),
}
FOLDERS = {
    "primary": "final",
    "replay": "replication",
    "notes": "notes",
    "example": "example",
    "budget": "budget/result",
}
CONTROLS = ("stock", "rewired", "reference")
POLICIES = ("first", "retry")
STATUSES = ("walked", "fell", "short", "invalid", "unstable", "missing")
logger = logging.getLogger(__name__)


def starts(group, i):
    first = 1_843_000 if group == "budget" else 1_842_000
    return [first + 3 * i + k for k in range(3)]


def select(rows, n):
    """Input is in seed-major order. Fix every decision before joining scores or loading archives."""
    if len(rows) != n * len(RUN_SEEDS):
        raise ValueError("incomplete structural flags")
    return [choose([r["error"] for r in rows[i::n]]) for i in range(n)]


def answer_dir(source, group, arm, seed):
    folder = source / FOLDERS[group]
    return (folder if group == "example" else folder / arm) / f"seed{seed}"


def compact_arm(source, group, arm):
    return [
        compact(arm, row)
        for seed in RUN_SEEDS
        for row in read_rows(answer_dir(source, group, arm, seed) / "answers.jsonl")
    ]


def pack(source, out):
    """Make score logs for a fresh inference run without exporting the programs or exception text."""
    out.mkdir(parents=True, exist_ok=False)
    for group, arms in ARMS.items():
        rows = [row for arm in arms for row in compact_arm(source, group, arm)]
        (out / (group + ".jsonl")).write_bytes(encode(rows))
    checked_runs(out)


def archive(source, group, arm, seed, item):
    if group in ("budget", "example"):
        root = answer_dir(source, group, arm, seed) / "edits"
    else:
        root = source / FOLDERS[group] / "weights" / arm / f"seed{seed}"
    return root / f"{item}.npz"


def inputs_for(source, logs, group, items):
    rows = read_rows(logs / f"{group}.jsonl")
    batches = {a: [r for r in rows if r["arm"] == a] for a in ARMS[group]}
    if len(rows) != sum(map(len, batches.values())):
        raise ValueError("unknown arm")
    choices = {a: select(batch, len(items)) for a, batch in batches.items()}
    inputs = [{} for _ in items]
    for arm, batch in batches.items():
        variant = "example" if "example" in (group, arm) else ("notes" if group == "notes" else "standard")
        analyze(batch, items, (arm,), variant)
        if group == "budget" and any(r["completion_tokens"] > 4096 for r in batch):
            raise ValueError("short token budget exceeded")
        for i, item in enumerate(items):
            samples = batch[i :: len(items)]
            valid = [r["error"] is None for r in samples]
            pick = choices[arm][i]
            paths = [archive(source, group, arm, s, item.item_id) for s in RUN_SEEDS]
            if [p.is_file() for p in paths] != valid:
                raise ValueError(f"archive availability mismatch for {arm}, {item.item_id}")
            path, score = (None, None) if pick is None else (paths[pick], samples[pick]["score"])
            inputs[i][arm] = (valid, pick, path, score)
    return inputs


def check_score(recorded, measured):
    if not np.isclose(recorded, measured, rtol=0, atol=1e-7) or (recorded > THRESHOLD) != (measured > THRESHOLD):
        raise ValueError("score mismatch for selected archive")


def load_selected(item, path, score):
    import walking  # noqa: PLC0415 - the records-only recount needs no physics engine

    stock = item.weights()
    exact = walking.surgery_hw.reference_edit(stock, item)
    try:
        weights = walking._load_edit(path, exact)
    except (BadZipFile, EOFError, ValueError):
        return None, None
    measured, error = item.score(weights, stock)
    if error is not None:
        raise ValueError("invalid edited weights")
    check_score(score, measured)
    return weights, measured


def run_item(model, item, seeds, inputs, empty):
    import walking  # noqa: PLC0415 - simulation only

    # Run the original controls with no candidate files, then share their stock distances across arms.
    controls = {k: [] for k in CONTROLS}
    for s in seeds:
        runs = walking.walk_case(model, item, empty, s)["runs"]
        for name in CONTROLS:
            controls[name].append(runs[name])

    def attempt(weights, seed, stock_m):
        poses = []
        try:
            result = walking.rollout_controller(
                model,
                weights,
                walking.hardware_observer(item.target),
                lambda action: walking.surgery_hw.targets_hw(item.target, action),
                seconds=walking.DURATION,
                seed=seed,
                frames=poses,
            )
        except FloatingPointError:
            return {"status": "unstable"}
        return walking._outcome(poses, result["fell_at"], stock_m, model.qpos0[0])

    arms = {}
    for arm, (valid, pick, path, score) in inputs.items():
        digest = measured = None
        outcomes = [{"status": "missing"} for _ in seeds]
        if path is not None:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            weights, measured = load_selected(item, path, score)
            if weights is None:
                outcomes = [{"status": "invalid"} for _ in seeds]
            else:
                outcomes = [
                    attempt(weights, s, stock["distance"]) for s, stock in zip(seeds, controls["stock"], strict=True)
                ]
        arms[arm] = {
            "structural_ok": valid,
            "accepted_seed": pick,
            "npz_sha256": digest,
            "score": score,
            "measured_score": measured,
            "runs": outcomes,
        }
    return {
        "item_id": item.item_id,
        "content_hash": item.content_hash,
        "starts": seeds,
        "controls": controls,
        "arms": arms,
    }


def statuses(case, policy):
    if policy == "first" and case["accepted_seed"] != 0:
        return ["missing"] * 3
    return [run["status"] for run in case["runs"]]


def measure(cases, policy):
    results = [statuses(c, policy) for c in cases]
    counts = Counter(s for row in results for s in row)
    if any(len(r) != 3 for r in results) or counts.keys() - set(STATUSES):
        raise ValueError("unexpected replay outcomes")
    attempts = (
        len(cases)
        if policy == "first"
        else sum(3 if c["accepted_seed"] is None else c["accepted_seed"] + 1 for c in cases)
    )
    return {
        "manuals": len(cases),
        "attempts": attempts,
        "no_edit": sum(row == ["missing"] * 3 for row in results),
        "total": 3 * len(cases),
        "walked": counts["walked"],
        "walk_rate": counts["walked"] / (3 * len(cases)),
        "all_three": sum(row == ["walked"] * 3 for row in results),
        "status": {k: counts[k] for k in STATUSES},
    }


def effect(delta):
    result = paired(delta)
    return {
        "delta_pp": 100 * result.pop("delta"),
        "interval_95_pp": [100 * v for v in result.pop("interval_95")],
        **result,
    }


def compare(left, right):
    """Right minus left, resampling whole manuals with all three starts kept together."""
    if len(left) != len(right):
        raise ValueError("unmatched arms")

    def indicators(cases, policy):
        return (np.array([statuses(c, policy) for c in cases]) == "walked").astype(int).T

    results = {}
    for policy in POLICIES:
        a, b = indicators(left, policy), indicators(right, policy)
        results[policy] = {
            **effect(b - a),
            "all_three": effect(b.min(axis=0, keepdims=True) - a.min(axis=0, keepdims=True)),
        }
    return results


def summarize(group, rows, items):
    for i, (row, item) in enumerate(zip(rows, items, strict=True)):
        if (row["item_id"], row["content_hash"], row["starts"]) != (item.item_id, item.content_hash, starts(group, i)):
            raise ValueError("wrong manual or start order")
        if row["arms"].keys() != set(ARMS[group]):
            raise ValueError("unexpected arms")
        for arm in row["arms"].values():
            pick = choose([None if ok else "failed" for ok in arm["structural_ok"]])
            if pick != arm["accepted_seed"] or (pick is None) != (arm["npz_sha256"] is None):
                raise ValueError("incorrect retry choice")
            if any((r["status"] == "missing") != (pick is None) for r in arm["runs"]):
                raise ValueError("missing outcome disagrees with choice")
            if arm["measured_score"] is not None:
                check_score(arm["score"], arm["measured_score"])
    runs = {a: [r["arms"][a] for r in rows] for a in ARMS[group]}
    controls = {k: measure([{"accepted_seed": 0, "runs": r["controls"][k]} for r in rows], "first") for k in CONTROLS}
    arms = {a: {p: measure(cases, p) for p in POLICIES} for a, cases in runs.items()}
    contrasts = {
        f"trained_minus_{a}": compare(runs[a], runs["trained"])
        for a in ("base", "example")
        if a in runs and "trained" in runs
    }
    return {"comparison": group, "controls": controls, "arms": arms, "contrasts": contrasts}


def recount(out):
    groups = {}
    records = {}
    original, fresh = problems(32103), problems(32104)
    for group in ARMS:
        rows = read_rows(out / group / "records.jsonl")
        records[group] = rows
        groups[group] = summarize(group, rows, fresh if group == "budget" else original)
        if group not in ("primary", "budget") and [r["controls"] for r in rows] != [
            r["controls"] for r in records["primary"]
        ]:
            raise ValueError("controls differ on matched starts")
    long_example = compare(
        [r["arms"]["base"] for r in records["example"]], [r["arms"]["trained"] for r in records["primary"]]
    )
    return {"comparisons": groups, "trained_minus_example": long_example}


def simulate(group, source, logs, scene, out):
    import walking  # noqa: PLC0415 - simulation only

    items = problems(32104 if group == "budget" else 32103)
    manifest = walking.load_items(source / ("budget" if group == "budget" else "final") / "items.jsonl")
    if list(manifest.values()) != items:
        raise ValueError("different manuals than the registered comparison")
    inputs = inputs_for(source, logs, group, items)
    model = walking.load_scene(scene)
    dest = out / group
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    with (dest / "records.jsonl").open("x") as f:
        for i, item in enumerate(items):
            row = run_item(model, item, starts(group, i), inputs[i], dest)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if (i + 1) % 10 == 0:
                f.flush()
                logger.info("%s: %s manuals complete", group, i + 1)
    return summarize(group, rows, items)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--comparison", choices=ARMS)
    mode.add_argument("--recount", action="store_true")
    mode.add_argument("--pack", action="store_true", help="extract compact scores from five new inference runs")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--scene", type=Path)
    args = parser.parse_args()
    if args.pack:
        if args.source is None:
            parser.error("--pack needs --source")
        pack(args.source, args.out)
        return
    if args.recount:
        result = recount(args.out)
        path = args.out / "combined.json"
        if path.exists():
            if json.loads(path.read_text()) != result:
                raise ValueError("recount disagrees with existing combined report")
            logger.info("Verified the existing combined report")
            return
    else:
        if None in (args.source, args.logs, args.scene):
            parser.error("--comparison needs --source, --logs and --scene")
        result = simulate(args.comparison, args.source, args.logs, args.scene, args.out)
        path = args.out / args.comparison / "summary.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
