"""Separate motor prose from the order of the named home angles, using one fixed checkpoint.

Generating and scoring require a disposable container without credentials or networking.
Recounting uses only the numerical log and prompt digests.
"""

import argparse
import hashlib
import json
import logging
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from budget_eval import LIMIT
from prompt_variants import question
from read_results import analyze_prompts, compact
from surgery_harness import score_completion
from transfer import RUN_SEEDS, THRESHOLD, encode, paired, problems, read_rows
from transfer_eval import sample, serve

DRAW = 32105
ARMS = ("table", "table_reversed", "sentences", "sentences_reversed")
PROMPTS_SHA256 = "65b77b1ab559855fa8f8e54c6c2d7584a7bc37a48086552d135cfec6ce535fd5"
logger = logging.getLogger(__name__)


def manual(item, arm):
    if arm not in ARMS:
        raise ValueError("unknown manual format")
    sentences = arm.startswith("sentences")
    text = question(item, "notes" if sentences else "standard")
    # The original notes variant already reverses this list.
    if sentences == arm.endswith("_reversed"):
        return text
    header = "home (rad) and physical standing angle (rad) per joint:\n"
    before, homes = text.split(header)
    rows, rest = homes.split("\n\n", 1)
    if len(rows.splitlines()) != len(item.target.joints):
        raise ValueError("missing named angles")
    return before + header + "\n".join(reversed(rows.splitlines())) + "\n\n" + rest


def prompts(items, arm):
    return [{"item_id": it.item_id, "recipe": it.recipe, "prompt": manual(it, arm)} for it in items]


def locked_items():
    items = problems(DRAW)
    payload = b"".join(encode(prompts(items, arm)) for arm in ARMS)
    if hashlib.sha256(payload).hexdigest() != PROMPTS_SHA256:
        raise ValueError("manuals or order changed")
    return items


def recount(rows, items):
    if len(rows) != len(ARMS) * len(RUN_SEEDS) * len(items):
        raise ValueError("expected all four formats on every request")
    stats, flags = {}, {}
    for arm in ARMS:
        batch = [r for r in rows if r["arm"] == arm]
        texts = [manual(it, arm) for it in items]
        stats[arm] = analyze_prompts(batch, items, [arm], texts, LIMIT)[arm]
        flags[arm] = {
            "passed": np.array([r["score"] > THRESHOLD for r in batch], dtype=int),
            "usable": np.array([r["error"] is None for r in batch], dtype=int),
        }
    effects = {}
    for label, before, after in (
        ("reverse_in_table", "table", "table_reversed"),
        ("reverse_in_sentences", "sentences", "sentences_reversed"),
        ("sentences_in_order", "table", "sentences"),
        ("sentences_reversed", "table_reversed", "sentences_reversed"),
    ):
        effects[label] = {
            key: paired((flags[after][key] - flags[before][key]).reshape(len(RUN_SEEDS), len(items)))
            for key in ("passed", "usable")
        }
    return {"arms": stats, "effects": effects}


def execute(job):
    item, row, folder = job
    return score_completion(row["content"], item, edit_path=folder / f"{item.item_id}.npz")


def score(rows, cases, directory):
    folder = directory / "edits"
    folder.mkdir()
    jobs = [(it, r, folder) for it, r in zip(cases, rows, strict=True)]
    with ProcessPoolExecutor(max_workers=12) as pool:
        yield from pool.map(execute, jobs)


def run(model, revision, out):
    items = locked_items()
    questions = {arm: prompts(items, arm) for arm in ARMS}
    return run_study(model, revision, out, items, questions, DRAW, PROMPTS_SHA256, recount)


def run_study(model, revision, out, items, questions, draw, digest, analyze):
    """Rotate the presentation order while keeping the same request seed for each matched question."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a pinned revision")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("expected a new output folder")
    arms = tuple(questions)
    batches = []
    with serve(model, out / "server.log", revision):
        for seed in RUN_SEEDS:
            for arm in arms[seed:] + arms[:seed]:
                directory = out / arm / f"seed{seed}"
                directory.mkdir(parents=True)
                inputs = questions[arm]
                start = time.monotonic()
                rows = sample(model, inputs, seed, LIMIT)
                batch = {"arm": arm, "seed": seed, "seconds": time.monotonic() - start}
                logger.info("%s", json.dumps(batch))
                if len(rows) != len(items) or any(r["model"] != model for r in rows):
                    raise ValueError("wrong batch or model")
                batches.append(batch)
                (directory / "raw.jsonl").write_bytes(encode(rows))
    settings = {
        "model": model,
        "revision": revision,
        "item_seed": draw,
        "seeds": RUN_SEEDS,
        "temperature": 1.0,
        "reasoning_effort": "low",
        "max_tokens": LIMIT,
        "prompts_sha256": digest,
        "batches": batches,
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    trials = []
    for batch in batches:
        arm = batch["arm"]
        directory = out / arm / f"seed{batch['seed']}"
        rows = read_rows(directory / "raw.jsonl")
        for row, result in zip(rows, score(rows, items, directory), strict=True):
            trials.append(compact(arm, {**row, **result}))
    report = analyze(trials, items)
    (out / "trials.jsonl").write_bytes(encode(trials))
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--model-revision")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recount", type=Path)
    args = parser.parse_args()
    if args.recount:
        result = recount(read_rows(args.recount), locked_items())
    elif args.model and args.model_revision and args.out:
        result = run(args.model, args.model_revision, args.out)
    else:
        parser.error("pass --recount LOG or MODEL --model-revision SHA --out DIRECTORY")
    print(json.dumps(result, indent=2, allow_nan=False))  # noqa: T201
