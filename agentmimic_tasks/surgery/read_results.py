"""Recount public trial logs on CPU or extract them from a scored run. Never execute an answer."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from prompt_variants import VARIANTS, question
from transfer import ITEM_SEED, MAX_TOKENS, RUN_SEEDS, THRESHOLD, encode, paired, problems, read_rows, summarize


def compact(arm, row):
    """Keep request identity and measurements. Free-text model output and exceptions stay private."""
    keys = (
        "seed",
        "request_seed",
        "item_id",
        "recipe",
        "prompt_sha256",
        "score",
        "finish_reason",
        "completion_tokens",
    )
    return {
        "arm": arm,
        **{k: row[k] for k in keys},
        "error": None if row["error"] is None else "failed",
        "answer_sha256": hashlib.sha256(row["content"].encode()).hexdigest(),
    }


def analyze(rows, items, arms, variant="standard"):
    return analyze_prompts(rows, items, arms, [question(it, variant) for it in items], MAX_TOKENS)


def analyze_prompts(rows, items, arms, prompts, max_tokens):
    n = len(items) * len(RUN_SEEDS)
    if not n or len(rows) != n * len(arms) or len(prompts) != len(items):
        raise ValueError("expected every case once per seed and arm")
    hashes = [hashlib.sha256(text.encode()).hexdigest() for text in prompts]
    report, flags = {}, {}
    for a, arm in enumerate(arms):
        batch = rows[a * n : (a + 1) * n]
        for j, row in enumerate(batch):
            run, i = divmod(j, len(items))
            seed = RUN_SEEDS[run]
            it = items[i]
            if (
                row["arm"] != arm
                or row["item_id"] != it.item_id
                or row["recipe"] != it.recipe
                or row["seed"] != seed
                or row["request_seed"] != seed * 1_000_003 + i
                or row["prompt_sha256"] != hashes[i]
                or not re.fullmatch("[0-9a-f]{64}", row["answer_sha256"])
                or row["finish_reason"] not in ("stop", "length")
                or type(row["completion_tokens"]) is not int
                or not 0 <= row["completion_tokens"] <= max_tokens
                or not 0 <= row["score"] <= 1
                or (row["error"] is not None and row["score"] != 0)
            ):
                raise ValueError(f"invalid result for {arm}, seed {seed}, case {it.item_id}")
        passes = np.array([r["score"] > THRESHOLD for r in batch])
        flags[arm] = passes.reshape(len(RUN_SEEDS), len(items))
        report[arm] = {
            **summarize(batch),
            "passes_by_seed": flags[arm].sum(axis=1).tolist(),
            "passes_by_manual": np.bincount(flags[arm].sum(axis=0), minlength=len(RUN_SEEDS) + 1).tolist(),
            # Same generation budget throughout. These counts do not simulate a lower token limit.
            "stopped_and_passed": {
                str(limit): sum(
                    row["finish_reason"] == "stop" and row["score"] > THRESHOLD and row["completion_tokens"] <= limit
                    for row in batch
                )
                for limit in (2048, 4096, 8192, 16384, MAX_TOKENS)
                if limit <= max_tokens
            },
        }
    if len(arms) == 2:
        b, t = flags["base"], flags["trained"]
        report["pass_rate"] = paired(t.astype(int) - b)
        report["paired_counts"] = {
            "both": int((b & t).sum()),
            "only_trained": int((~b & t).sum()),
            "only_base": int((b & ~t).sum()),
            "neither": int((~b & ~t).sum()),
        }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="standard")
    parser.add_argument("--item-seed", type=int, default=ITEM_SEED)
    parser.add_argument("--from-run", type=Path, help="extract a new compact log from the full scored run")
    args = parser.parse_args(argv)
    labels = ("base",) if args.variant == "example" else ("base", "trained")
    items = problems(args.item_seed)
    if args.from_run is None:
        rows = read_rows(args.log)
    else:
        if (args.from_run / "items.jsonl").read_bytes() != encode([item.to_dict() for item in items]):
            raise ValueError("saved manuals differ from requested draw")
        rows = []
        for arm in labels:
            folder = args.from_run if args.variant == "example" else args.from_run / arm
            for seed in RUN_SEEDS:
                batch = read_rows(folder / f"seed{seed}" / "answers.jsonl")
                rows.extend(compact(arm, r) for r in batch)
    result = analyze(rows, items, labels, args.variant)
    if args.from_run is not None:
        with args.log.open("xb") as f:
            f.write(encode(rows))
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
