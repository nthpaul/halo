"""Compare the final training checkpoints on development data before opening the new test.

The sampling path runs generated code. Use only a fresh container without credentials or internet.
"""

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

from budget_eval import LIMIT
from format_eval import score
from layout_challenge import prompts
from read_results import compact
from surgery_hw import generate
from transfer import encode, read_rows, summarize
from transfer_eval import sample, serve

MODELS = ("table", "lookup")
FORMATS = ("standard", "shuffled", "notes")


def development():
    return [it for it in generate(32101, 400) if it.network == "g1"][:32]


def recount(rows):
    items = development()
    inputs = [p for k in FORMATS for p in prompts(items, k)]
    n = len(inputs)
    if len(rows) != n * len(MODELS):
        raise ValueError("incomplete screen")
    report = {}
    for i, arm in enumerate(MODELS):
        batch = rows[n * i : n * (i + 1)]
        for j, (row, q) in enumerate(zip(batch, inputs, strict=True)):
            if (
                row["arm"] != arm
                or row["layout"] != FORMATS[j // len(items)]
                or row["seed"] != 0
                or row["request_seed"] != j
                or row["item_id"] != q["item_id"]
                or row["recipe"] != q["recipe"]
                or row["prompt_sha256"] != hashlib.sha256(q["prompt"].encode()).hexdigest()
                or not re.fullmatch("[a-f0-9]{64}", row["answer_sha256"])
                or row["finish_reason"] not in ("length", "stop")
                or type(row["completion_tokens"]) is not int
                or not 0 <= row["completion_tokens"] <= LIMIT
                or not 0 <= row["score"] <= 1
                or (row["error"] is not None and row["score"] != 0)
            ):
                raise ValueError(f"invalid response for {arm} at {j}")
        report[arm] = {
            **summarize(batch),
            "formats": {k: summarize([r for r in batch if r["layout"] == k]) for k in FORMATS},
        }
    report["selected"] = max(MODELS, key=lambda name: report[name]["passed"])
    return report


def run(models, out):
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()) or len(set(models)) != len(MODELS):
        raise ValueError("select two distinct checkpoints and a new output directory")
    items = development()
    inputs = [p for k in FORMATS for p in prompts(items, k)]
    results = []
    for model, name in zip(models, MODELS, strict=True):
        with serve(model, out / f"{name}.log"):
            rows = sample(model, inputs, 0, LIMIT)
            if len(rows) != len(inputs) or any(r["model"] != model for r in rows):
                raise ValueError("unexpected server response")
            (out / f"{name}.jsonl").write_bytes(encode(rows))
        for i, layout in enumerate(FORMATS):
            folder = out / name / layout
            folder.mkdir(parents=True)
            group = rows[i * len(items) : (i + 1) * len(items)]
            for row, result in zip(group, score(group, items, folder), strict=True):
                results.append({"layout": layout, **compact(name, {**row, **result})})
    report = recount(results)
    (out / "trials.jsonl").write_bytes(encode(results))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="table checkpoint directory followed by lookup checkpoint directory")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recount", type=Path)
    args = parser.parse_args()
    if args.recount:
        result = recount(read_rows(args.recount))
    elif len(args.models) == 2 and args.out:
        result = run(args.models, args.out)
    else:
        parser.error("pass two model paths and --out DIRECTORY or --recount LOG")
    print(json.dumps(result, allow_nan=False, indent=2))  # noqa: T201
