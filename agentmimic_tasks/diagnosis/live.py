"""One diagnosis during a continuous G1 walk. Run replay.py --split test first to freeze the comparison.

python live.py --scene <scene.xml> --reference <test/records.jsonl> --out <new_directory> [--film]
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import replay
from diagnose import HEALTHY, SAMPLES, alignment, baseline, cases, question
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_sim import FALL_HEIGHT, rollout_controller
from walking import load_scene

DELAYS_MS = (0, 100, 300)
ARMS = ("rule", "known")
TICK_MS = round(replay.PERIOD * 1000)


def walk(model, weights, seed, alert, fault, arm, delay_ms, frames=None):
    """Read 17 complete samples including the unmodified last command. Change signs on a later tick."""
    if arm not in ("unchanged", *ARMS) or delay_ms not in DELAYS_MS:
        raise ValueError("unknown arm or wait")
    interface = Interface()
    motor, sensor = replay._signs(fault)
    fix_motor, fix_sensor = replay._signs(HEALTHY)
    samples, states = [], []
    step = 0
    decision = applied_step = None
    switch = alert + SAMPLES + delay_ms // TICK_MS
    snapshot_end = alert + SAMPLES + max(DELAYS_MS) // TICK_MS if arm == "unchanged" else switch

    def read(data, action, t):
        nonlocal step, fix_motor, fix_sensor, applied_step
        step += 1
        if step <= snapshot_end:
            states.append(np.concatenate((data.qpos, data.qvel, action)))
        if step == switch and decision not in (None, HEALTHY) and data.qpos[2] >= FALL_HEIGHT:
            fix_motor, fix_sensor = replay._signs(decision)
            applied_step = step
        q, v = data.qpos[7:], data.qvel[6:]
        if step >= alert:
            v = v * sensor * fix_sensor
            if step < alert + SAMPLES:
                samples.append([q.copy() - DEFAULT, v.copy()])
        return observe(interface, q, v, data.qpos[3:7], data.qvel[3:6], action, t)

    def write(action):
        nonlocal decision
        command = action * fix_motor * motor if step >= alert else action
        if alert <= step < alert + SAMPLES:
            samples[-1].append(action * ACTION_SCALE)
            if len(samples) == SAMPLES:
                if arm == "rule":
                    decision = baseline(alignment(np.asarray(samples)))
                elif arm == "known":
                    decision = fault
        return targets(interface, command)

    result = rollout_controller(
        model,
        weights,
        read,
        write,
        seconds=replay.SECONDS,
        seed=seed,
        frames=frames,
        after_fall=1.0 if frames is not None else 0.0,
    )
    if frames is not None and result["fell_at"] is not None:
        at = round(result["fell_at"] / replay.PERIOD) - 1
        result["distance"] = float(frames[at][0] - model.qpos0[0])
    if len(samples) != SAMPLES or not np.isfinite(result["distance"]):
        raise ValueError(f"incomplete or unstable trial for seed {seed}")
    result.update(decision=decision, applied_step=applied_step)
    return result, np.asarray(samples), np.asarray(states)


def trial(model, weights, case):
    fault, seed, alert, order = case
    stock, _ = replay.walk(model, weights, seed, alert, HEALTHY)
    before, trace, path = walk(model, weights, seed, alert, fault, "unchanged", 0)
    before["ok"] = replay._success(before, stock)
    prompt = question(alignment(trace), order)
    item_id = hashlib.sha256(prompt.encode()).hexdigest()[:16]
    runs = {}
    for arm in ARMS:
        runs[arm] = {}
        for delay in DELAYS_MS:
            result, samples, states = walk(model, weights, seed, alert, fault, arm, delay)
            if not np.array_equal(trace, samples) or not np.array_equal(path[: len(states)], states):
                raise ValueError(f"pre-intervention trajectory changed on {item_id} for {arm} at {delay} ms")
            result["ok"] = replay._success(result, stock)
            result["prefix_sha256"] = hashlib.sha256(states.tobytes()).hexdigest()
            runs[arm][str(delay)] = result
    return {
        "item_id": item_id,
        "label": fault,
        "seed": seed,
        "alert_step": alert,
        "stock": stock,
        "before": before,
        "trace": trace.tolist(),
        **runs,
    }


def check_reference(row, frozen):
    """Use the saved restart record only to verify this run after all decisions have been made."""
    if any(row[key] != frozen[key] for key in ("item_id", "label", "seed", "alert_step", "stock", "trace")):
        raise ValueError("case or samples differ from the frozen record")
    if any(row["before"][k] != v for k, v in frozen["before"].items()) or row["before"]["ok"] != frozen["before_ok"]:
        raise ValueError("untreated trajectory changed")
    if any(run["decision"] != frozen["guess"] for run in row["rule"].values()):
        raise ValueError("signal rule changed")


def compare(before, after):
    pairs = list(zip(before, after, strict=True))
    return {
        "falls": sum(b["fell_at"] is not None for b in after),
        "prevented": sum(a["fell_at"] is not None and b["fell_at"] is None for a, b in pairs),
        "new_falls": sum(a["fell_at"] is None and b["fell_at"] is not None for a, b in pairs),
        "walks": sum(b["ok"] for b in after),
        "restored": sum(not a["ok"] and b["ok"] for a, b in pairs),
        "lost": sum(a["ok"] and not b["ok"] for a, b in pairs),
    }


def summarize(rows):
    before = [r["before"] for r in rows]
    falls = [r for r in rows if r["before"]["fell_at"] is not None]
    demo = next((r for r in falls if r["rule"]["0"]["fell_at"] is None), falls[0] if falls else None)
    result = {
        "cases": len(rows),
        "observed_ms": (SAMPLES - 1) * TICK_MS,
        "unchanged": {"falls": len(falls), "walks": sum(b["ok"] for b in before)},
        "example": demo["item_id"] if demo else None,
        "delays": [],
    }
    for delay in DELAYS_MS:
        result["delays"].append(
            {
                "extra_ms": delay,
                "after_alert_ms": SAMPLES * TICK_MS + delay,
                **{arm: compare(before, [r[arm][str(delay)] for r in rows]) for arm in ARMS},
            }
        )
    return result


def film(model, weights, row, out):
    import film_walking  # noqa: PLC0415 - only rendering needs Pillow

    poses = {"unchanged": [], "rule": []}
    for arm, reference in (("unchanged", row["before"]), ("rule", row["rule"]["0"])):
        result, trace, _ = walk(model, weights, row["seed"], row["alert_step"], row["label"], arm, 0, poses[arm])
        if any(reference[k] != v for k, v in result.items()) or not np.array_equal(trace, row["trace"]):
            raise ValueError("movie diverged from recorded trial")
    film_walking.PANELS = tuple(poses)
    film_walking.DURATION = replay.SECONDS
    film_walking.POSTER = 4.8
    film_walking._video(model, poses, out / "live")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory")
    model = load_scene(args.scene)
    with np.load(replay.CONTROLLER / "g1_policy_weights.npz", allow_pickle=False) as archive:
        weights = dict(archive)
    rows = [trial(model, weights, case) for case in cases("test")]
    reference = [json.loads(line) for line in args.reference.read_text().splitlines()]
    for row, frozen in zip(rows, reference, strict=True):
        check_reference(row, frozen)
    result = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.film and result["example"]:
        film(model, weights, next(r for r in rows if r["item_id"] == result["example"]), args.out)
    for row in rows:
        del row["trace"]
    (args.out / "records.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
