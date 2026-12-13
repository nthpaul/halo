"""Does changing a joint's name consistently throughout the manual change the model's answer?

Run sampling only in an isolated environment. The recount path reads public measurements on CPU.
"""

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

import layout_challenge
import layout_reader
import numpy as np
from format_eval import LIMIT, run_study
from read_results import analyze_prompts
from surgery_task import LEGS
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, problems, read_rows

DRAW = 32107
ARMS = ("familiar", "swapped", "codes")
PROMPTS_SHA256 = "a2f06ef2029c503f3f225e055fcbd56bf1944f778fb2978e10ff9d82add1c8ea"
JOINTS = LEGS["g1_legs"]


def rename(text, mapping):
    """Replace all labels in a single pass. A left-to-right swap must not reprocess the new text."""
    pattern = r"\b(?:" + "|".join(map(re.escape, mapping)) + r")\b"
    return re.sub(pattern, lambda m: mapping[m.group()], text)


def canonical(text):
    """Recover the usual G1 names from the printed controller order alone."""
    first = text.split("ROBOT B: datasheet")[0]
    labels = re.findall(r"^\d+ \| (\w+) \| ", first, re.MULTILINE)
    if len(labels) != len(JOINTS) or len(set(labels)) != len(JOINTS):
        raise ValueError("expected a distinct name for each source joint")
    return rename(text, dict(zip(labels, JOINTS, strict=True)))


def manual(item, arm):
    ordinary = layout_challenge.manual(item, "shuffled")
    if arm == "familiar":
        return ordinary
    if arm == "swapped":
        labels = JOINTS[6:] + JOINTS[:6]
    elif arm == "codes":
        candidates = [f"J{i}" for i in range(10, 100)]
        labels = sorted(candidates, key=lambda s: hashlib.sha256((item.item_id + "/" + s).encode()).digest())[:12]
    else:
        raise ValueError("unknown label variant")
    text = rename(ordinary, dict(zip(JOINTS, labels, strict=True)))
    if canonical(text) != ordinary:
        raise ValueError("relabeling changed the problem")
    return text


def prompts(items):
    return {
        arm: [{"item_id": it.item_id, "recipe": it.recipe, "prompt": manual(it, arm)} for it in items] for arm in ARMS
    }


def locked_items():
    items = problems(DRAW)
    payload = b"".join(encode(entries) for entries in prompts(items).values())
    if hashlib.sha256(payload).hexdigest() != PROMPTS_SHA256:
        raise ValueError("unexpected labels, problems or ordering")
    return items


def recount(rows, items):
    if len(rows) != len(ARMS) * len(RUN_SEEDS) * len(items):
        raise ValueError("expected all three names on every case and seed")
    reports, passed = {}, {}
    for arm in ARMS:
        batch = [row for row in rows if row["arm"] == arm]
        texts = [manual(item, arm) for item in items]
        reports[arm] = analyze_prompts(batch, items, [arm], texts, LIMIT)[arm]
        passed[arm] = np.array([row["score"] > THRESHOLD for row in batch], dtype=int).reshape(
            len(RUN_SEEDS), len(items)
        )
    changes = {arm: paired(passed[arm] - passed["familiar"]) for arm in ARMS[1:]}
    return {"arms": reports, "pass_rate_change": changes}


def reader(text, weights):
    return layout_reader.edit(canonical(text), weights)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--model-revision")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recount", type=Path)
    args = parser.parse_args()
    cases = locked_items()
    if args.recount:
        report = recount(read_rows(args.recount), cases)
    elif args.model and args.model_revision and args.out:
        report = run_study(
            args.model, args.model_revision, args.out, cases, prompts(cases), DRAW, PROMPTS_SHA256, recount
        )
    else:
        parser.error("provide a model, --model-revision and --out, or --recount")
    print(json.dumps(report, allow_nan=False, indent=2))  # noqa: T201
