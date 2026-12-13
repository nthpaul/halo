"""Audit IMU rounding in the two mixed-layout runs. Use only numeric logs and optional saved arrays."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import surgery_hw as hw
from joint_order import ARMS, TOL, load
from layout_challenge import locked_items, presentation
from read_results import analyze
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, read_rows

SENSITIVITY = 0.99
VARIANTS = ("normalized", "raw", "inverse_transpose")
JOBS = {"primary": "", "replay": "replay-"}


def sign_flip(gains):
    """Count both tails of the sign-flip distribution of integer net wins per manual, ties included."""
    ways = Counter({0: 1})
    for gain in gains:
        updated = Counter()
        for total, n in ways.items():
            updated[total + gain] += n
            updated[total - gain] += n
        ways = updated
    observed = abs(sum(gains))
    return sum(n for value, n in ways.items() if abs(value) >= observed) / (2 ** len(gains))


def thresholds(scores):
    """Scores in model, sampling seed, manual order. Only the pass indicator varies."""
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("expected finite command scores between zero and one")
    counts = {}
    for cutoff in (THRESHOLD, SENSITIVITY, 0.9):
        base, trained = (scores > cutoff).astype(int)
        delta = trained - base
        counts[str(cutoff)] = {
            "base": int(base.sum()),
            "trained": int(trained.sum()),
            "paired": paired(delta),
            "two_sided_sign_flip": sign_flip(delta.sum(axis=0).tolist()),
        }
    return counts


def references(item):
    """Vary only the gyro and accelerometer conversion, leaving every other weight fixed."""
    ref = hw.reference_edit(item.weights(), item)
    key = hw.input_key(ref)
    rotation = item.target.imu_matrix()
    q = np.asarray(item.target.imu_quat)
    # Every term in R(q) - I is quadratic. Undo normalization without changing the scorer.
    raw = np.eye(3) + (q @ q) * (rotation - np.eye(3))

    def replace(matrix):
        candidate = {**ref, key: ref[key].copy()}
        for sensor in ("gyro", "accel"):
            block = item.target.slices()[sensor]
            candidate[key][:, block] = ref[key][:, block] @ rotation.T @ matrix
        return candidate

    return ref, replace(raw), replace(np.linalg.inv(raw.T))


def classify(edit, predictions):
    hits = []
    for label, ref in zip(VARIANTS, predictions, strict=True):
        if all(np.allclose(edit[k], v, rtol=TOL, atol=TOL) for k, v in ref.items()):
            # Exactly unit quaternions give coincident predictions.
            if label == "normalized":
                return label
            hits.append(label)
    if len(hits) > 1:
        raise ValueError("ambiguous unnormalized prediction")
    return hits[0] if hits else "other"


def inspect_archives(folder, items, records):
    if (folder / "items.jsonl").read_bytes() != encode([it.to_dict() for it in items]):
        raise ValueError("saved manuals differ from the locked draw")
    root = folder / "weights"
    paths = [root / r["arm"] / f"seed{r['seed']}" / (r["item_id"] + ".npz") for r in records]
    expected = {p for p, r in zip(paths, records, strict=True) if r["npz_sha256"] is not None}
    if set(root.rglob("*.npz")) != expected:
        raise ValueError("archive set does not match saved attempts")
    for i, (path, row) in enumerate(zip(paths, records, strict=True)):
        if path not in expected:
            yield "missing"
            continue
        refs = references(items[i % len(items)])
        arrays, digest = load(path, refs[0])
        if digest != row["npz_sha256"]:
            raise ValueError(f"wrong saved controller for {row['item_id']}")
        yield classify(arrays, refs)


def attempts(logs, job, items, arrays):
    prefix = JOBS[job]
    scores = read_rows(logs / f"{job}.jsonl")
    analyze(scores, items, ARMS, "mixed")
    order = read_rows(logs / f"{prefix}order/records.jsonl")
    walks = read_rows(logs / f"{prefix}walking/trials.jsonl")
    trials = {(w["item_id"], w["seed"]): w for w in walks}
    if len(trials) != len(walks) or len(walks) != len(items) * len(RUN_SEEDS):
        raise ValueError("expected one walking trial for each manual and seed")
    if arrays:
        labels = inspect_archives(arrays, items, order)
        saved = None
    else:
        saved = read_rows(logs / "precision" / f"{job}.jsonl")
        labels = (r["match"] for r in saved)
    for i, (row, prior, label) in enumerate(zip(scores, order, labels, strict=True)):
        item = items[i % len(items)]
        trial = trials[item.item_id, row["seed"]]
        run = trial["runs"][row["arm"]]
        stock = trial["runs"]["stock"]
        missing = row["error"] is not None
        if (
            any(row[k] != prior[k] for k in ("item_id", "arm", "seed", "score"))
            or prior["group"] != presentation(item.item_id)
            or trial["content_hash"] != item.content_hash
            or trial["recipe"] != item.recipe
            or stock["status"] != "walked"
            or stock["walked"] is not True
            or run["status"] not in ("walked", "short", "fell", "missing")
            or run["walked"] != (run["status"] == "walked")
            or (run["status"] == "missing") != missing
            or (run["distance"] is None) != missing
            or not np.isfinite(stock["distance"])
            or (prior["replayed_score"] is None) != missing
            or (prior["npz_sha256"] is None) != missing
            or (prior["matches"] is None) != missing
            or (label == "missing") != missing
            or label not in (*VARIANTS, "other", "missing")
        ):
            raise ValueError(f"unmatched {job} attempt {i}")
        if not missing:
            for score in (prior["replayed_score"], run["score"]):
                if not np.isclose(score, row["score"], rtol=0, atol=1e-7) or (score > THRESHOLD) != (
                    row["score"] > THRESHOLD
                ):
                    raise ValueError(f"replayed score changed for {job} attempt {i}")
            normalized = prior["matches"]["all_weights"] in ("original", "both")
            if normalized != (label == "normalized") or not np.isfinite(run["distance"]):
                raise ValueError(f"normalized match or walking distance changed for {job} attempt {i}")
        record = {
            **{k: prior[k] for k in ("item_id", "arm", "seed", "group", "score", "npz_sha256")},
            "imu_quat": list(item.target.imu_quat),
            "match": label,
            "walked": run["walked"],
            "stock_m": stock["distance"],
            "distance_m": run["distance"],
        }
        if saved is not None and saved[i] != record:
            raise ValueError(f"mismatched audit record for {job} attempt {i}")
        yield record


def summarize(rows, n):
    matrix = np.array([r["score"] for r in rows]).reshape(len(ARMS), len(RUN_SEEDS), n)
    report = {"commands": thresholds(matrix)}
    for arm in ARMS:
        batch = [r for r in rows if r["arm"] == arm]
        near = [r for r in batch if SENSITIVITY < r["score"] <= THRESHOLD]
        gaps = [abs(r["distance_m"] - r["stock_m"]) * 1000 for r in near]
        report[arm] = {
            "walks": sum(r["walked"] for r in batch),
            "all": dict(Counter(r["match"] for r in batch)),
            "moved": dict(Counter(r["match"] for r in batch if r["group"] != "standard")),
            "strict": dict(Counter(r["match"] for r in batch if r["score"] > THRESHOLD)),
            "borderline": dict(Counter(r["match"] for r in near)),
            "borderline_walks": sum(r["walked"] for r in near),
            "max_abs_distance_gap_mm": max(gaps, default=None),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, help="directory with both balanced runs")
    parser.add_argument("--arrays", type=Path, nargs=2, metavar=("PRIMARY", "REPEAT"))
    parser.add_argument("--out", type=Path, help="new directory for the audit from saved arrays")
    args = parser.parse_args(argv)
    if bool(args.out) != bool(args.arrays):
        parser.error("supply --arrays and --out together to regenerate the evidence")
    items = locked_items()
    errors = [abs(float(np.linalg.norm(item.target.imu_quat)) - 1) for item in items]
    report = {
        "manuals": len(items),
        "nonunit": sum(v > 0 for v in errors),
        "max_norm_deviation": max(errors),
        "primary_threshold": THRESHOLD,
        "post_hoc_thresholds": [SENSITIVITY, 0.9],
        "array_atol_and_rtol": TOL,
    }
    batches = {}
    for i, job in enumerate(JOBS):
        rows = list(attempts(args.logs, job, items, args.arrays[i] if args.arrays else None))
        report[job] = summarize(rows, len(items))
        batches[job] = encode(rows)
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for job, data in batches.items():
            (args.out / f"{job}.jsonl").write_bytes(data)
        (args.out / "summary.json").write_text(body)
    sys.stdout.write(body)


if __name__ == "__main__":
    main()
