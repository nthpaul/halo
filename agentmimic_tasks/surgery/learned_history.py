"""Replace each saved edit's previous-action columns with the stock columns and rescore on CPU.

Read the standard primary trial as numeric arrays and JSON only. No walks or answer execution.
"""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import surgery_hw as hw
from transfer import ITEM_SEED, RUN_SEEDS, THRESHOLD, check_batch, encode, paired, problems, prompt_digest, read_rows

ARMS = ("base", "trained")
SCORE_ATOL = 1e-7
OUTCOMES = {
    (True, True): "retained_pass",
    (True, False): "pass_to_fail",
    (False, True): "fail_to_pass",
    (False, False): "retained_failure",
}


def forget_units(stock, edited, item):
    """Match controller/command_history.py without importing its physics dependencies."""
    key = hw.input_key(stock)
    matrix = edited[key].copy()
    matrix[:, item.target.slices()["last_action"]] = stock[key][:, item.source.slices()["last_action"]]
    return {**edited, key: matrix}


def first_action_gap(item, edited, partial):
    """Largest difference in physical targets at the four zero-history starts."""
    extra = {"foot_contact": np.zeros(2), "battery": np.array([48.0])}
    last = np.zeros(len(item.target.joints))
    gaps = []
    for seq in hw.trajectories(item):
        x = hw.observe_hw(item.target, seq[0], last, extra)
        a, b = (hw.targets_hw(item.target, hw.forward(w, x[None], None)[0][0]) for w in (edited, partial))
        gaps.append(np.abs(a - b))
    return float(np.max(gaps))


def replay(item, path, original):
    stock = item.weights()
    raw = path.read_bytes()
    archive = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError(f"expected NPZ at {path}")
    with archive:
        if sorted(archive.files) != sorted(stock):
            raise ValueError(f"wrong layers at {path}")
        edited = {}
        for key in stock:
            value = archive[key]
            if value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"invalid array {key} at {path}")
            edited[key] = value.astype(np.float64, copy=False)

    # HwItem.score checks every shape and uses the same physical targets for both replays.
    score, error = item.score(edited, stock)
    passed = original > THRESHOLD
    if error or not np.isclose(score, original, rtol=0, atol=SCORE_ATOL) or passed != (score > THRESHOLD):
        raise ValueError(f"original score mismatch at {path}: {error or (original, score)}")
    partial = forget_units(stock, edited, item)
    gap = first_action_gap(item, edited, partial)
    if not gap < 1e-12:
        raise ValueError(f"first command changed at {path}: {gap}")
    ablated, error = item.score(partial, stock)
    if error or not 0 <= ablated <= 1:
        raise ValueError(f"invalid ablation at {path}: {error or ablated}")
    return {
        "array_sha256": hashlib.sha256(raw).hexdigest(),
        "replayed_score": score,
        "first_gap_rad": gap,
        "ablated_score": ablated,
        "outcome": OUTCOMES[passed, ablated > THRESHOLD],
    }


def records(trial, items, arm, model):
    for seed in RUN_SEEDS:
        batch = Path(arm) / f"seed{seed}"
        answers = read_rows(trial / batch / "answers.jsonl")
        check_batch(answers, items, seed, model, scored=True)
        folder = trial / "weights" / batch
        expected = {r["item_id"] for r in answers if r["error"] is None}
        if not folder.is_dir() or {p.stem for p in folder.glob("*.npz")} != expected:
            raise ValueError(f"saved edits do not match answers in {folder}")
        for item, answer in zip(items, answers, strict=True):
            result = {
                "array_sha256": None,
                "replayed_score": None,
                "first_gap_rad": None,
                "ablated_score": None,
                "outcome": "invalid",
            }
            if answer["error"] is None:
                result = replay(item, folder / f"{item.item_id}.npz", answer["score"])
            yield {
                "arm": arm,
                "seed": seed,
                "item_id": item.item_id,
                "content_hash": item.content_hash,
                "answer_sha256": hashlib.sha256(answer["content"].encode()).hexdigest(),
                "recipe": item.recipe,
                "original_score": answer["score"],
                **result,
            }


def totals(rows):
    counts = Counter(r["outcome"] for r in rows)
    before = counts["retained_pass"] + counts["pass_to_fail"]
    after = counts["retained_pass"] + counts["fail_to_pass"]
    gaps = [r["first_gap_rad"] for r in rows if r["first_gap_rad"] is not None]
    return {
        "answers": len(rows),
        **{key: counts[key] for key in (*OUTCOMES.values(), "invalid")},
        "original_passes": before,
        "ablated_passes": after,
        "original_rate": before / len(rows),
        "ablated_rate": after / len(rows),
        "lost_fraction_of_passes": counts["pass_to_fail"] / before if before else None,
        "max_first_gap_rad": max(gaps, default=None),
    }


def run(trial, out):
    if out.exists():
        raise FileExistsError(out)
    if out.resolve().is_relative_to(trial.resolve()):
        raise ValueError("write outside the trial")
    items = problems(ITEM_SEED)
    manifest = read_rows(trial / "items.jsonl")
    for row, item in zip(manifest, items, strict=True):
        if hw.HwItem.from_dict(row) != item or row["content_hash"] != item.content_hash:
            raise ValueError(f"manual or hash mismatch at {item.item_id}")

    saved = json.loads((trial / "paired.json").read_text())
    spec = {
        "variant": "standard",
        "seeds": list(RUN_SEEDS),
        "items": len(items),
        "prompts_sha256": prompt_digest(items),
    }
    if any(saved[k] != v for k, v in spec.items()) or saved["base"]["model"] == saved["trained"]["model"]:
        raise ValueError("expected two distinct models on the standard primary trial")
    summary = {**spec, "pass_above": THRESHOLD, "tolerance_rad": hw.TOLERANCE, "replay_atol": SCORE_ATOL}
    rows = []
    for arm in ARMS:
        arm_rows = list(records(trial, items, arm, saved[arm]["model"]))
        result = totals(arm_rows)
        per_seed = [totals([r for r in arm_rows if r["seed"] == seed]) for seed in RUN_SEEDS]
        expected = saved[arm]
        for counts, logged in zip([result, *per_seed], [expected, *expected["per_seed"]], strict=True):
            if (counts["answers"], counts["original_passes"], counts["invalid"]) != (
                logged["answers"],
                logged["passed"],
                logged["errors"],
            ):
                raise ValueError(f"{arm} totals differ from paired.json")
        delta = [(r["outcome"] == "fail_to_pass") - (r["outcome"] == "pass_to_fail") for r in arm_rows]
        summary[arm] = {
            **result,
            "per_seed": per_seed,
            "paired_change": paired(np.array(delta).reshape(len(RUN_SEEDS), len(items))),
        }
        rows.extend(arm_rows)
    out.mkdir(parents=True)
    (out / "trials.jsonl").write_bytes(encode(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True, help="primary standard trial with answers and weights")
    parser.add_argument("--out", type=Path, required=True, help="new directory outside the trial")
    args = parser.parse_args(argv)
    run(args.trial, args.out)


if __name__ == "__main__":
    main()
