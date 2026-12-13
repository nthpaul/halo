"""Test each controller edit with a second, unannounced joint-level fault while walking.

The separate diagnostic stream exposes measured joint angles, reported velocities and requested targets.
Language model programs never run here. Only precomputed arrays enter the simulator.
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import replay
import walking
from diagnose import HEALTHY, NAMES
from g1_interface import DEFAULT, Interface
from g1_sim import FALL_HEIGHT, physical_state, rollout, rollout_controller
from response_eval import CALIBRATION, calibration_walk
from response_model import ResponseMonitor, fit
from transfer import paired, read_rows
from walking import surgery_hw as hw
from walking_stats import ARMS, SEEDS

logger = logging.getLogger(__name__)
SYSTEMS = ("reference", *ARMS)


def schedule(ids):
    if len(ids) != 60 or len(set(ids)) != 60:
        raise ValueError("expected 60 distinct hardware IDs")
    rng = np.random.default_rng(535310)
    plan = []
    for sample in SEEDS:
        motors = rng.permutation(list(NAMES) * 5)
        sensors = rng.permutation(list(NAMES) * 5)
        for i, item_id in enumerate(ids):
            for label in (f"motor {motors[i]}", f"sensor {sensors[i]}", HEALTHY):
                plan.append(
                    {
                        "sample": sample,
                        "item_id": item_id,
                        "seed": 912000 + 60 * sample + i,
                        "onset": int(rng.integers(40, 160)) if label != HEALTHY else 251,
                        "label": label,
                    }
                )
    return plan


def walk(model, weights, robot, seed, onset, label, solver):
    """The extra fault acts on the joint side of the new interface. Both loops read the same reported speed."""
    motor, sensor = replay._signs(label)
    fix_motor, fix_sensor = replay._signs(HEALTHY)
    tick = 0
    states = []
    decision = call = applied = measurement = None

    def read(data, action, t):
        nonlocal tick, measurement, applied, fix_motor, fix_sensor
        tick += 1
        states.append(np.concatenate((data.qpos, data.qvel, action)))
        if call is not None and tick == call + 1 and data.qpos[2] >= FALL_HEIGHT:
            fix_motor, fix_sensor = replay._signs(decision)
            applied = tick
        state = physical_state(data, t)
        state["dq"] = state["dq"] * fix_sensor
        if tick >= onset:
            state["dq"] *= sensor
        measurement = state["q"] - DEFAULT, state["dq"]
        return hw.observe_hw(robot, state, action, walking.HW_EXTRA)

    def write(action):
        nonlocal decision, call
        target = hw.targets_hw(robot, action)
        offset = target - DEFAULT
        if solver is not None and decision is None:
            decision = solver.observe(np.stack((*measurement, offset)))
            if decision is not None:
                call = tick
        if tick >= onset:
            return DEFAULT + motor * fix_motor * offset
        if applied is not None:
            return DEFAULT + fix_motor * offset
        return target

    result = rollout_controller(model, weights, read, write, seconds=replay.SECONDS, seed=seed)
    if not np.isfinite(result["distance"]):
        raise FloatingPointError("nonfinite distance")
    result.update(decision=decision, call_step=call, applied_step=applied)
    return result, np.asarray(states)


def failed(reason):
    return {key: {"status": reason} for key in ("unchanged", "monitor")}


def counts(rows, mode):
    tally = Counter(row[mode]["status"] for row in rows)
    return {**tally, "walked": tally["walked"], "total": len(rows)}


def transition(rows):
    pairs = [(row["unchanged"]["status"], row["monitor"]["status"]) for row in rows]
    return {
        "gained": sum(a != "walked" and b == "walked" for a, b in pairs),
        "lost": sum(a == "walked" and b != "walked" for a, b in pairs),
        "prevented": sum(a == "fell" and b in ("short", "walked") for a, b in pairs),
        "induced": sum(a in ("short", "walked") and b == "fell" for a, b in pairs),
    }


def evaluate_pair(model, item, weights, case, stock, dynamics):
    runs, previous = {}, None
    for mode, solver in (("unchanged", None), ("monitor", ResponseMonitor(dynamics))):
        try:
            result, states = walk(model, weights, item.target, case["seed"], case["onset"], case["label"], solver)
        except FloatingPointError:
            runs[mode] = {"status": "unstable"}
            continue
        if mode == "unchanged":
            previous = states
        elif previous is not None:
            prefix = result["applied_step"] or len(states)
            if not np.array_equal(states[:prefix], previous[:prefix]):
                raise ValueError("correction changed an earlier state")
        result["status"] = "fell" if result["fell_at"] is not None else "short"
        if replay._success(result, stock):
            result["status"] = "walked"
        runs[mode] = result
    return runs


def read_edits(root, item, sample, answers):
    original = item.weights()
    exact = hw.reference_edit(original, item)
    edits = {"reference": exact}
    for arm in ARMS:
        answer = answers[arm, sample, item.item_id]
        path = root / "weights" / arm / f"seed{sample}" / f"{item.item_id}.npz"
        if not path.exists():
            if answer["error"] is None:
                raise ValueError("successful answer missing saved weights")
            edits[arm] = "missing"
            continue
        if answer["error"] is not None:
            raise ValueError("unexpected saved controller for rejected answer")
        try:
            edit = walking._load_edit(path, exact)
        except (BadZipFile, EOFError, ValueError):
            edits[arm] = "invalid"
            continue
        score, error = item.score(edit, original)
        if error or not np.isclose(score, answer["score"], rtol=0, atol=1e-7):
            raise ValueError("saved controller disagrees with scored answer")
        edits[arm] = edit
    return edits


def summarize(rows):
    def successes(system, mode):
        return np.array([r["runs"][system][mode]["status"] == "walked" for r in rows], dtype=int).reshape(3, 60, 3)

    report = {}
    for system in SYSTEMS:
        report[system] = {}
        for kind in ("all", "motor", "sensor", HEALTHY):
            subset = [r["runs"][system] for r in rows if kind == "all" or r["label"].split()[0] == kind]
            report[system][kind] = {**{m: counts(subset, m) for m in ("unchanged", "monitor")}, **transition(subset)}
    trained = successes("trained", "monitor")
    for name, control in (
        ("trained_vs_base", successes("base", "monitor")),
        ("monitor_effect", successes("trained", "unchanged")),
    ):
        report[name] = paired((trained - control).mean(axis=2))
    return report


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--trial", required=True, type=Path, help="completed paired transfer directory")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    items = walking.load_items(args.trial / "items.jsonl")
    plan = schedule(list(items))
    answers = {}
    for arm in ARMS:
        for sample in SEEDS:
            rows = read_rows(args.trial / arm / f"seed{sample}" / "answers.jsonl")
            if [r["item_id"] for r in rows] != list(items) or any(r["seed"] != sample for r in rows):
                raise ValueError("unexpected cases or sampling seeds")
            answers.update({(arm, sample, r["item_id"]): r for r in rows})
    args.out.mkdir(parents=True)
    model = walking.load_scene(args.scene)
    weights = next(iter(items.values())).weights()
    dynamics = fit([calibration_walk(model, weights, s) for s in CALIBRATION])
    records = []
    with (args.out / "records.jsonl").open("x") as out:
        for i in range(0, len(plan), 3):
            case = plan[i]
            item = items[case["item_id"]]
            stock = rollout(model, weights, Interface(), seconds=replay.SECONDS, seed=case["seed"])
            if stock["fell_at"] is not None or stock["distance"] <= 0:
                raise ValueError("invalid healthy reference")
            edits = read_edits(args.trial, item, case["sample"], answers)
            for trial in plan[i : i + 3]:
                runs = {}
                for arm, edit in edits.items():
                    runs[arm] = (
                        failed(edit)
                        if isinstance(edit, str)
                        else evaluate_pair(model, item, edit, trial, stock, dynamics)
                    )
                original = runs["reference"]["unchanged"]
                if trial["label"] == HEALTHY and (
                    original["status"] != "walked" or abs(original["distance"] - stock["distance"]) > 1e-6
                ):
                    raise ValueError("analytical control failed")
                row = {**trial, "stock": stock, "runs": runs}
                records.append(row)
                out.write(json.dumps(row, allow_nan=False) + "\n")
            if len(records) % 30 == 0:
                out.flush()
                logger.info("Completed %d of %d", len(records), len(plan))
    (args.out / "summary.json").write_text(json.dumps(summarize(records), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
