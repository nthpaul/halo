"""Check saved G1 edits against joint names, a reversal, or the order of the printed angles."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import layout_challenge as layouts
import numpy as np
import surgery_hw as hw
from prompt_variants import question
from read_results import analyze
from transfer import ITEM_SEED, THRESHOLD, encode, problems, read_rows

ARMS = ("base", "trained")
TOL = 1e-10
LABELS = ("neither", "original", "reversed", "both")
MIXED_LABELS = ("neither", "original", "printed", "both")
REVERSE = slice(None, None, -1)
FIELDS = ("input_bias", "output", "all_weights")


def angle_order(item, text):
    """Read the actual named rows, independent of the randomization used to print them."""
    _, tail = text.split(layouts.HOME)
    names = [line.partition(":")[0].strip() for line in tail.split("\n\n", 1)[0].splitlines()]
    slots = {joint: i for i, joint in enumerate(item.source.joints)}
    if len(names) != len(slots) or set(names) != slots.keys():
        raise ValueError("expected one angle row for each controller joint")
    return [slots[name] for name in names]


def references(item, order=REVERSE):
    """Permute sensor rows and action columns together. Motor ports stay fixed. The first study used reversal."""
    w = item.weights()
    t, c, a, e = hw.edit_maps(item)
    for name in ("joint_pos", "joint_vel", "last_action"):
        s = item.source.slices()[name]
        t[s], c[s] = t[s][order].copy(), c[s][order].copy()
    key = hw.input_key(w)
    bias = key.replace("weight", "bias")
    head = hw.output_prefix(w)
    other = dict(w)
    other[key] = w[key] @ t
    other[bias] = w[bias] + w[key] @ c
    other[head + ".weight"] = a[:, order] @ w[head + ".weight"]
    other[head + ".bias"] = a[:, order] @ w[head + ".bias"] + e
    return hw.reference_edit(w, item), other


def matches(edit, original, alternative, labels=LABELS):
    def flags(ref):
        same = {k: np.allclose(edit[k], value, rtol=TOL, atol=TOL) for k, value in ref.items()}
        return same["lstm.bias_ih_l0"], same["actor.2.weight"] and same["actor.2.bias"], all(same.values())

    return {
        name: labels[int(x) + 2 * int(y)]
        for name, x, y in zip(FIELDS, flags(original), flags(alternative), strict=True)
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
    rows = read_rows(logs / ("primary.jsonl" if group == "mixed" else f"{group}.jsonl"))
    analyze(rows, items, ARMS, "standard" if group == "primary" else group)
    weights = root / "weights"
    paths = [weights / r["arm"] / f"seed{r['seed']}" / f"{r['item_id']}.npz" for r in rows]
    expected = {p for r, p in zip(rows, paths, strict=True) if r["error"] is None}
    if expected != set(weights.rglob("*.npz")) or any(r["error"] not in (None, "failed") for r in rows):
        raise ValueError("archive set does not match compact log")
    for i, (row, path) in enumerate(zip(rows, paths, strict=True)):
        item = items[i % len(items)]
        score = digest = result = None
        if row["error"] is None:
            order = angle_order(item, question(item, group)) if group == "mixed" else REVERSE
            refs = references(item, order)
            edit, digest = load(path, refs[0])
            score, error = item.score(edit, item.weights())
            saved = row["score"]
            if error or not np.isclose(score, saved, rtol=0, atol=1e-7) or (score > THRESHOLD) != (saved > THRESHOLD):
                raise ValueError(f"score mismatch for {item.item_id}")
            result = matches(edit, *refs, MIXED_LABELS if group == "mixed" else LABELS)
        yield {
            "group": layouts.presentation(item.item_id) if group == "mixed" else group,
            "arm": row["arm"],
            "item_id": item.item_id,
            "seed": row["seed"],
            "score": row["score"],
            "replayed_score": score,
            "npz_sha256": digest,
            "matches": result,
        }


def summarize(rows, labels=LABELS):
    usable = [r["matches"] for r in rows if r["matches"] is not None]
    report = {"attempts": len(rows), "usable": len(usable), "missing": len(rows) - len(usable)}
    for field in FIELDS:
        counts = Counter(r[field] for r in usable)
        report[field] = {label: counts[label] for label in labels}
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--primary", type=Path)
    mode.add_argument("--mixed", type=Path)
    parser.add_argument("--notes", type=Path)
    for flag in ("--logs", "--out"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args(argv)
    if bool(args.primary) != bool(args.notes):
        parser.error("use --primary with --notes, or --mixed alone")
    summary = {"atol": TOL, "rtol": TOL}
    if args.mixed:
        rows = list(records(args.mixed, args.logs, "mixed", layouts.locked_items()))
        groups, labels = layouts.ARMS, MIXED_LABELS
    else:
        items = problems(ITEM_SEED)
        rows = list(records(args.primary, args.logs, "primary", items))
        rows.extend(records(args.notes, args.logs, "notes", items))
        groups, labels = ("primary", "notes"), LABELS
    for group in groups:
        batch = [r for r in rows if r["group"] == group]
        summary[group] = {a: summarize([r for r in batch if r["arm"] == a], labels) for a in ARMS}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "records.jsonl").write_bytes(encode(rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
