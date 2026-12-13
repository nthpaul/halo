"""Fault localization after one recording of a rewired simulated G1. Use only saved numerical edits.

The recorder sees the simulator. The two deployment solvers see controller files and/or raw
signals. The scoring harness compares each decision with a known-map control and a new start.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import port_reader as reader
import port_walk
from diagnose import HEALTHY
from g1_interface import Interface
from g1_sim import rollout
from layout_challenge import locked_items
from port_walk import hw
from read_results import analyze
from response_eval import CALIBRATION, calibration_walk
from response_model import fit
from transfer import THRESHOLD, encode, read_rows
from walking import _load_edit, load_scene
from walking_stats import ARMS, SEEDS

logger = logging.getLogger(__name__)
WINDOWS = {"200ms": (10, 0.9), "500ms": (25, 0.4), "end": (None, 0.2)}
METHODS = ("weights", "signals", "manual", "fallback")


def schedule(items):
    if len(items) != 60 or len({it.item_id for it in items}) != 60:
        raise ValueError("expected 60 unique interfaces")
    rng = np.random.default_rng(2026121307)
    cases = []
    for sample in SEEDS:
        ports = rng.permutation(np.tile(np.arange(12), 5))
        directions = rng.permutation(np.repeat([-0.4, 0.4], 30))
        for i, item in enumerate(items):
            port = int(ports[i])
            index = 60 * sample + i
            sensor = item.target.slices()["motor_vel"].start + port
            coupled = bool(np.count_nonzero(item.target.coupling[port]) == 2)
            for push in (0.0, float(directions[i])):
                for fault in (f"motor {port}", f"sensor {sensor}", HEALTHY):
                    cases.append(
                        {
                            "item_id": item.item_id,
                            "sample": sample,
                            "start": 2030000 + index,
                            "restart": 2031000 + index,
                            "push": push,
                            "fault": fault,
                            "port": port,
                            "coupled": coupled,
                        }
                    )
    return cases


def trace_hash(x, u):
    h = hashlib.sha256()
    for buffer in (x, u):
        h.update(np.array(buffer.shape, dtype="<i8").tobytes())
        h.update(buffer.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def verdicts(decoded, manual, dynamics, x, u):
    calls = {}
    for name, (end, threshold) in WINDOWS.items():
        a, b = x[:end], u[:end]
        signals = reader.signals_only(a, b, minimum=threshold)
        weights = "invalid" if decoded is None else reader.diagnose(decoded, dynamics, a, b)
        reference = reader.diagnose(manual, dynamics, a, b)
        calls[name] = {
            "weights": weights,
            "signals": signals,
            "manual": reference,
            "fallback": signals if weights == HEALTHY else weights,
        }
    return calls


def first_walk(scene, item, weights, archive, dynamics, case, prefixes, path):
    try:
        run, x, u = port_walk.record(scene, weights, item.target, case["start"], case["fault"], push=case["push"])
    except FloatingPointError:
        return {
            "archive": archive,
            "trace": "",
            "steps": 0,
            "first": {"distance": None, "fell_at": None, "push_ticks": 0},
            "calls": {key: dict.fromkeys(METHODS, "invalid") for key in WINDOWS},
        }
    if path:
        np.savez(path, observations=x, requests=u)
    key = case["fault"]
    prefix = trace_hash(x[:20], u[:20])
    if case["push"] == 0:
        prefixes[key] = prefix
    elif key in prefixes and prefixes[key] != prefix:
        raise ValueError("push changed the history before it was applied")
    try:
        decoded = reader.recover(item.weights(), weights)
    except (np.linalg.LinAlgError, ValueError):
        decoded = None
    # The known-map arm is the only diagnostic supplied with information from the manual.
    manual = reader.Coordinates(*hw.edit_maps(item))
    calls = verdicts(decoded, manual, dynamics, x, u)
    return {
        "archive": archive,
        "trace": trace_hash(x, u),
        "steps": len(x),
        "first": {k: run[k] for k in ("distance", "fell_at", "push_ticks")},
        "calls": calls,
    }


def replay_fixes(scene, weights, robot, case, first):
    """Apply one proposed sign change per method on the same new start, plus controls."""
    fixes = {HEALTHY, case["fault"], *first["calls"]["end"].values()} - {"invalid"}
    output = {}
    for fix in sorted(fixes):
        try:
            result, _, _ = port_walk.record(scene, weights, robot, case["restart"], case["fault"], fix)
            output[fix] = {k: result[k] for k in ("distance", "fell_at")}
        except FloatingPointError:
            output[fix] = {"distance": None, "fell_at": None}
    return output


def installations(trial, log, items):
    if (trial / "items.jsonl").read_bytes() != encode([item.to_dict() for item in items]):
        raise ValueError("incorrect draw")
    rows = read_rows(log)
    analyze(rows, items, ARMS, "mixed")
    index = {item.item_id: item for item in items}
    edits = {}
    for row in rows:
        arm, sample, name = row["arm"], row["seed"], row["item_id"]
        key = arm, sample, name
        item = index[name]
        file = trial / "weights" / arm / f"seed{sample}" / (name + ".npz")
        if file.is_file() != (row["error"] is None):
            raise ValueError("launchable edits differ from the recorded run")
        if not file.is_file():
            edits[key] = None
            continue
        raw = item.weights()
        weights = _load_edit(file, hw.reference_edit(raw, item))
        score, error = item.score(weights, raw)
        if error or abs(score - row["score"]) > 1e-7 or (score > THRESHOLD) != (row["score"] > THRESHOLD):
            raise ValueError(f"score mismatch for {key}")
        edits[key] = weights, hashlib.sha256(file.read_bytes()).hexdigest()
    return edits


def save_row(f, row, i):
    f.write(json.dumps(row, allow_nan=False) + "\n")
    if (i + 1) % 120 == 0:
        f.flush()
        logger.info("Completed %d cases", i + 1)


def record_all(scene, items, cases, edits, dynamics, out, traces):
    """Write all predictions before simulating any restart."""
    with (out / "diagnoses.jsonl").open("x") as f:
        for i, case in enumerate(cases):
            if i % 6 == 0:
                prefixes = {arm: {} for arm in ARMS}
            item = items[case["item_id"]]
            row = dict(case)
            for arm in ARMS:
                entry = edits[arm, case["sample"], item.item_id]
                path = traces / f"{i:04d}-{arm}.npz" if traces else None
                row[arm] = (
                    None if entry is None else first_walk(scene, item, *entry, dynamics, case, prefixes[arm], path)
                )
            save_row(f, row, i)


def reset_all(scene, items, cases, edits, recordings, out):
    with (out / "restarts.jsonl").open("x") as f:
        for i, (case, first) in enumerate(zip(cases, recordings, strict=True)):
            if any(first[k] != v for k, v in case.items()):
                raise ValueError("changed restart schedule")
            item = items[case["item_id"]]
            if i % 6 == 0:
                reference = rollout(scene, item.weights(), Interface(), seconds=5.0, seed=case["restart"])
                if reference["fell_at"] is not None or not reference["distance"] > 0:
                    raise ValueError("invalid healthy reference")
                distance = reference["distance"]
            row = dict(case, stock=distance)
            for arm in ARMS:
                entry = edits[arm, case["sample"], item.item_id]
                if entry is None:
                    row[arm] = None
                    continue
                weights, digest = entry
                if first[arm]["archive"] != digest:
                    raise ValueError("changed controller file")
                row[arm] = replay_fixes(scene, weights, item.target, case, first[arm])
            save_row(f, row, i)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "trial", "log", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--traces", type=Path, help="optional directory for raw numerical recordings")
    args = parser.parse_args()
    items = locked_items()
    plan = schedule(items)
    index = {it.item_id: it for it in items}
    edits = installations(args.trial, args.log, items)
    scene = load_scene(args.scene)
    stock = items[0].weights()
    dynamics = fit([calibration_walk(scene, stock, n) for n in CALIBRATION])
    args.out.mkdir(parents=True)
    if args.traces:
        args.traces.mkdir(parents=True)
    record_all(scene, index, plan, edits, dynamics, args.out, args.traces)
    file = args.out / "diagnoses.jsonl"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    logger.info("Diagnoses before restarting: %s", digest)
    reset_all(scene, index, plan, edits, read_rows(file), args.out)
    if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise ValueError("the saved predictions changed during replay")


if __name__ == "__main__":
    main()
