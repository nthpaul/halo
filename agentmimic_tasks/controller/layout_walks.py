"""Walk all saved numeric G1 edits from the four-presentation test. Never load a model's answer text.

The sampling seed determines the same physical start in each condition. No usable edit means
no launch. Report that failure separately from the observed falls and short walks.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import walking

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surgery"))
import format_eval as study  # noqa: E402
import joint_order  # noqa: E402
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, read_rows  # noqa: E402

CONTROLS = ("stock", "rewired", "reference")
logger = logging.getLogger(__name__)


def key(row):
    return row["arm"], row["seed"], row["item_id"]


def archive(source, row):
    return source / row["arm"] / f"seed{row['seed']}" / "edits" / f"{row['item_id']}.npz"


def check_index(source, trials, arrays):
    valid = [r for r in trials if r["error"] is None]
    if any(r["error"] not in (None, "failed") for r in trials):
        raise ValueError("unrecognized execution status")
    if [(key(r), r["score"]) for r in valid] != [(key(r), r["score"]) for r in arrays]:
        raise ValueError("archive index differs from compact results")
    if set(source.rglob("*.npz")) != {archive(source, r) for r in valid}:
        raise ValueError("saved archives do not match successful executions")


def checked_edit(item, path, meta):
    refs = joint_order.references(item)
    edit, digest = joint_order.load(path, refs[0])
    if digest != meta["npz_sha256"] or joint_order.matches(edit, *refs) != meta["matches"]:
        raise ValueError(f"wrong archive or joint-order match for {item.item_id}")
    score, error = item.score(edit, item.weights())
    for recorded in (meta["score"], meta["replayed_score"]):
        if (
            error
            or not np.isclose(score, recorded, atol=1e-7, rtol=0)
            or (score > THRESHOLD) != (recorded > THRESHOLD)
        ):
            raise ValueError(f"command score mismatch for {item.item_id}")
    return {k: v.astype(np.float64, copy=False) for k, v in edit.items()}, score


def motion(model, item, weights, seed, stock_m, frames=None):
    poses = [] if frames is None else frames
    result = walking.rollout_controller(
        model,
        weights,
        walking.hardware_observer(item.target),
        lambda action: walking.surgery_hw.targets_hw(item.target, action),
        seconds=walking.DURATION,
        seed=seed,
        frames=poses,
        after_fall=1.0 if frames is not None else 0.0,
    )
    return walking._outcome(poses, result["fell_at"], stock_m, model.qpos0[0])


def attempt(model, item, trial, meta, source, stock_m):
    result = {
        "arm": trial["arm"],
        "seed": trial["seed"],
        "item_id": item.item_id,
        "content_hash": item.content_hash,
        "score": trial["score"],
        "replayed_score": None,
        "npz_sha256": None,
        "all_weights": None,
        "status": "no_launch",
        "walked": False,
        "distance": None,
        "fell_at": None,
        "upright_s": None,
    }
    if trial["error"] is not None:
        return result
    edit, score = checked_edit(item, archive(source, trial), meta)
    result.update(npz_sha256=meta["npz_sha256"], replayed_score=score, all_weights=meta["matches"]["all_weights"])
    try:
        result.update(motion(model, item, edit, trial["seed"], stock_m))
    except FloatingPointError:
        result["status"] = "unstable"
    return result


def counts(rows):
    status = Counter(r["status"] for r in rows)
    launched = len(rows) - status["no_launch"]
    falls = [r["fell_at"] for r in rows if r["status"] == "fell"]
    return {
        "attempts": len(rows),
        "launched": launched,
        **{k: status[k] for k in ("no_launch", "walked", "fell", "short", "unstable")},
        "walk_rate": status["walked"] / len(rows) if rows else None,
        "conditional_walk_rate": status["walked"] / launched if launched else None,
        "median_fall_s": float(np.median(falls)) if falls else None,
    }


def summarize(records, controls, items):
    by_arm = {}
    flags = {}
    for arm in study.ARMS:
        runs = [r for r in records if r["arm"] == arm]
        if [(r["seed"], r["item_id"]) for r in runs] != [(s, it.item_id) for s in RUN_SEEDS for it in items]:
            raise ValueError("incomplete or misordered physical starts")
        flags[arm] = np.asarray([r["walked"] for r in runs], dtype=int).reshape(len(RUN_SEEDS), len(items))
        by_arm[arm] = {
            **counts(runs),
            "command_passed": sum(r["score"] > THRESHOLD for r in runs),
            "passed_but_did_not_walk": sum(r["score"] > THRESHOLD and not r["walked"] for r in runs),
            "walked_but_did_not_pass": sum(r["score"] <= THRESHOLD and r["walked"] for r in runs),
            "by_all_weights": {k: counts([r for r in runs if r["all_weights"] == k]) for k in joint_order.LABELS},
        }
    effects = {
        name: paired(flags[after] - flags[before])
        for name, before, after in (
            ("reverse_in_table", "table", "table_reversed"),
            ("reverse_in_sentences", "sentences", "sentences_reversed"),
            ("sentences_in_order", "table", "sentences"),
            ("sentences_reversed", "table_reversed", "sentences_reversed"),
        )
    }
    return {
        "arms": by_arm,
        "walk_rate_changes": effects,
        "controls": {k: counts([r["runs"][k] for r in controls]) for k in CONTROLS},
    }


def run(source, logs, scene, out):
    items = study.locked_items()
    trials = read_rows(logs / "trials.jsonl")
    arrays = read_rows(logs / "arrays.jsonl")
    study.recount(trials, items)
    arms = study.ARMS
    expected = [(a, s, i.item_id) for s in RUN_SEEDS for a in arms[s:] + arms[:s] for i in items]
    if list(map(key, trials)) != expected:
        raise ValueError("request sequence differs from the frozen schedule")
    check_index(source, trials, arrays)
    index = {key(r): r for r in arrays}
    model = walking.load_scene(scene)
    out.mkdir(parents=True, exist_ok=False)
    controls = []
    distances = {}
    for item in items:
        for seed in RUN_SEEDS:
            row = walking.walk_case(model, item, out, seed)
            row["runs"] = {k: row["runs"][k] for k in CONTROLS}
            controls.append(row)
            distances[item.item_id, seed] = row["runs"]["stock"]["distance"]
    (out / "controls.jsonl").write_bytes(encode(controls))
    logger.info("Verified controls on %d matched starts", len(controls))
    cases = {i.item_id: i for i in items}
    records = []
    for t in trials:
        item = cases[t["item_id"]]
        stock = distances[item.item_id, t["seed"]]
        records.append(attempt(model, item, t, index.get(key(t)), source, stock))
        if len(records) % len(items) == 0:
            logger.info("%s, seed %d complete", t["arm"], t["seed"])
    report = summarize(records, controls, items)
    report.update(
        prompts_sha256=study.PROMPTS_SHA256,
        scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
        input_sha256={
            f: hashlib.sha256((logs / f).read_bytes()).hexdigest() for f in ("trials.jsonl", "arrays.jsonl")
        },
    )
    (out / "records.jsonl").write_bytes(encode(records))
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--source", "--logs", "--scene", "--out"):
        parser.add_argument(name, required=True, type=Path)
    run(**vars(parser.parse_args()))
