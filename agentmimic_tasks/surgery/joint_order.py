"""Check whether saved G1 edits match the controller joint order or its reversal. No answer execution."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import surgery_hw as hw
from read_results import analyze
from transfer import ITEM_SEED, THRESHOLD, encode, problems, read_rows

ARMS = ("base", "trained")
TOL = 1e-10
LABELS = ("neither", "original", "reversed", "both")
FIELDS = ("input_bias", "output", "all_weights")


def references(item):
    """Reverse joint rows inside each source input block and columns of the action map. Motor ports stay fixed."""
    w = item.weights()
    t, c, a, e = hw.edit_maps(item)
    for name in ("joint_pos", "joint_vel", "last_action"):
        s = item.source.slices()[name]
        t[s], c[s] = t[s][::-1].copy(), c[s][::-1].copy()
    key = hw.input_key(w)
    bias = key.replace("weight", "bias")
    head = hw.output_prefix(w)
    other = dict(w)
    other[key] = w[key] @ t
    other[bias] = w[bias] + w[key] @ c
    other[head + ".weight"] = a[:, ::-1] @ w[head + ".weight"]
    other[head + ".bias"] = a[:, ::-1] @ w[head + ".bias"] + e
    return hw.reference_edit(w, item), other


def matches(edit, original, reversed_order):
    def flags(ref):
        same = {k: np.allclose(edit[k], value, rtol=TOL, atol=TOL) for k, value in ref.items()}
        return same["lstm.bias_ih_l0"], same["actor.2.weight"] and same["actor.2.bias"], all(same.values())

    return {
        name: LABELS[int(x) + 2 * int(y)]
        for name, x, y in zip(FIELDS, flags(original), flags(reversed_order), strict=True)
    }


def load(path, reference):
    raw = path.read_bytes()
    archive = np.load(io.BytesIO(raw), allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("expected NPZ")
    with archive:
        if sorted(archive.files) != sorted(reference):
            raise ValueError("incorrect layer names")
        edit = dict(archive)
    for k, v in edit.items():
        if v.shape != reference[k].shape or v.dtype.kind != "f" or not np.isfinite(v).all():
            raise ValueError(f"invalid array {k}")
    return edit, hashlib.sha256(raw).hexdigest()


def records(root, logs, group, items):
    if (root / "items.jsonl").read_bytes() != encode([i.to_dict() for i in items]):
        raise ValueError("manual mismatch")
    rows = read_rows(logs / f"{group}.jsonl")
    analyze(rows, items, ARMS, "notes" if group == "notes" else "standard")
    weights = root / "weights"
    paths = [weights / r["arm"] / f"seed{r['seed']}" / f"{r['item_id']}.npz" for r in rows]
    expected = {p for r, p in zip(rows, paths, strict=True) if r["error"] is None}
    if expected != set(weights.rglob("*.npz")) or any(r["error"] not in (None, "failed") for r in rows):
        raise ValueError("archive set does not match compact log")
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        item = items[i % len(items)]
        score = digest = result = None
        if row["error"] is None:
            refs = references(item)
            edit, digest = load(path, refs[0])
            score, error = item.score(edit, item.weights())
            saved = row["score"]
            if error or not np.isclose(score, saved, rtol=0, atol=1e-7) or (score > THRESHOLD) != (saved > THRESHOLD):
                raise ValueError(f"score mismatch for {item.item_id}")
            result = matches(edit, *refs)
        yield {
            "group": group,
            "arm": row["arm"],
            "item_id": item.item_id,
            "seed": row["seed"],
            "score": row["score"],
            "replayed_score": score,
            "npz_sha256": digest,
            "matches": result,
        }


def summarize(rows):
    usable = [r["matches"] for r in rows if r["matches"] is not None]
    report = {"attempts": len(rows), "usable": len(usable), "missing": len(rows) - len(usable)}
    for field in FIELDS:
        counts = Counter(r[field] for r in usable)
        report[field] = {label: counts[label] for label in LABELS}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--primary", "--notes", "--logs", "--out"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args(argv)
    items = problems(ITEM_SEED)
    summary = {"atol": TOL, "rtol": TOL}
    rows = []
    for group, root in (("primary", args.primary), ("notes", args.notes)):
        batch = list(records(root, args.logs, group, items))
        summary[group] = {a: summarize([r for r in batch if r["arm"] == a]) for a in ARMS}
        rows.extend(batch)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "records.jsonl").write_bytes(encode(rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
