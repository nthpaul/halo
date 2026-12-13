"""Offline G1 sensor experiment, using Unitree's scene.xml and MuJoCo 3.3.7.

python agentmimic_tasks/diagnosis/replay.py --scene <g1_description/scene.xml> --split dev --out /tmp/alerts
Feed only prompt from prompts.jsonl to the model. Repeat with --answers <item_id,content,finish_reason JSONL>
in a fresh output folder to score one model run. Use --split test for held-out joints and fresh initial states.
"""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import mujoco
import numpy as np
from diagnose import HEALTHY, NAMES, SAMPLES, alignment, baseline, cases, prediction, question, summary

CONTROLLER = Path(__file__).resolve().parent.parent / "controller"
sys.path.insert(0, str(CONTROLLER))
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets  # noqa: E402
from g1_sim import DECIMATION, SIM_DT, rollout_controller  # noqa: E402

logger = logging.getLogger(__name__)
SECONDS = 5.0
PERIOD = SIM_DT * DECIMATION


def _signs(label: str) -> tuple[np.ndarray, np.ndarray]:
    motor, sensor = np.ones(len(NAMES)), np.ones(len(NAMES))
    if label != HEALTHY:
        kind, joint = label.split()
        channels = {"motor": motor, "sensor": sensor}
        channels[kind][NAMES.index(joint)] = -1
    return motor, sensor


def walk(model, weights, seed: int, alert: int, fault: str, repair: str = HEALTHY, frames=None):
    """Replay from reset. The model has access to the requested angle and measured speed, never the injected sign."""
    motor, sensor = _signs(fault)
    fix_motor, fix_sensor = _signs(repair)
    interface = Interface()
    samples = []
    step = 0

    def read(data, action, t):
        nonlocal step
        step += 1
        q, v = data.qpos[7:], data.qvel[6:]
        if step >= alert:
            v = v * sensor * fix_sensor
            if step < alert + SAMPLES:
                samples.append([q.copy() - DEFAULT, v.copy()])
        return observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)

    def write(action):
        if step >= alert:
            if step < alert + SAMPLES:
                samples[-1].append(action * ACTION_SCALE)
            action = action * fix_motor * motor
        return targets(interface, action)

    outcome = rollout_controller(model, weights, read, write, seconds=SECONDS, seed=seed, frames=frames)
    if not np.isfinite(outcome["distance"]):
        raise ValueError("non-finite walking distance")
    return outcome, np.asarray(samples)


def _success(walk_result: dict, healthy: dict) -> bool:
    return walk_result["fell_at"] is None and walk_result["distance"] >= 0.9 * healthy["distance"]


def trial(model, weights, case, answers):
    label, seed, alert, order = case
    stock, _ = walk(model, weights, seed, alert, HEALTHY)
    before, trace = walk(model, weights, seed, alert, label)
    oracle, _ = walk(model, weights, seed, alert, label, label)
    if (
        stock["fell_at"] is not None
        or stock["distance"] <= 0
        or oracle["fell_at"] is not None
        or abs(stock["distance"] - oracle["distance"]) > 1e-6
    ):
        raise ValueError(f"reference walk failed for seed {seed}")
    table = alignment(trace)
    prompt = question(table, order)
    item_id = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    if answers is not None and item_id not in answers:
        raise ValueError(f"missing prediction for {item_id}")
    guess = baseline(table) if answers is None else answers[item_id]
    after, _ = walk(model, weights, seed, alert, label, guess or HEALTHY)
    record = {
        "item_id": item_id,
        "seed": seed,
        "alert_step": alert,
        "label": label,
        "guess": guess,
        "correct": guess == label,
        "stock": stock,
        "before": before,
        "after": after,
        "oracle": oracle,
        "before_ok": _success(before, stock),
        "after_ok": _success(after, stock),
        "trace": trace.tolist(),
    }
    return {"item_id": item_id, "prompt": prompt}, record


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--answers", type=Path)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory")
    answers = None
    if args.answers:
        rows = [json.loads(line) for line in args.answers.read_text().splitlines()]
        answers = {r["item_id"]: prediction(r) for r in rows}
        if len(answers) != len(rows):
            parser.error("expected one answer per item")
    model = mujoco.MjModel.from_xml_path(str(args.scene))
    model.opt.timestep = SIM_DT
    weights = dict(np.load(CONTROLLER / "g1_policy_weights.npz"))
    if PERIOD != 0.02 or tuple(model.joint(i).name for i in range(1, model.njnt)) != tuple(
        f"{j}_joint" for j in NAMES
    ):
        raise ValueError("expected the 50 Hz Unitree G1 joint layout")
    results = [trial(model, weights, case, answers) for case in cases(args.split)]
    prompts, records = zip(*results, strict=True)
    ids = {p["item_id"] for p in prompts}
    if len(ids) != len(prompts) or (answers is not None and ids != set(answers)):
        parser.error("prompt IDs do not match the requested cases")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in (("prompts", prompts), ("records", records)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in data))
    result = {
        "solver": "model" if args.answers else "signal_rule",
        "split": args.split,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        **summary(records),
    }
    logger.info("%s", result)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
