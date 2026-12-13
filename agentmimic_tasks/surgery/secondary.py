"""Run matched checks with frozen prompts. Grade diagnosis and IFEval in their own CPU environments."""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
from instruction_check import INPUT_DIGEST, PROMPTS
from transfer import RUN_SEEDS, encode, paired, read_rows
from transfer_eval import BASE_MODEL, BASE_REVISION, sample, serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "general"))
from retention import FIRST_MATH, gsm8k, matches  # noqa: E402

logger = logging.getLogger(__name__)
COUNTS = {"diagnosis": 72, "math": FIRST_MATH, "science": 100, "tools": 60}
GRADED_SEPARATELY = {"diagnosis", "instructions"}


def load_cases(inputs: Path, *, remaining_math: bool, instructions: bool = False) -> tuple[dict, dict]:
    if remaining_math and instructions:
        raise ValueError("run the two follow-ups in separate jobs")
    cases, summary = {}, {}
    counts = {"math": gsm8k.SPLIT_SIZE - FIRST_MATH} if remaining_math else COUNTS
    if instructions:
        counts = {"instructions": PROMPTS}
    for task, count in counts.items():
        path = inputs / f"{task}.jsonl"
        cases[task] = read_rows(path)
        if len(cases[task]) != count or len({r["item_id"] for r in cases[task]}) != count:
            raise ValueError(f"expected {count} distinct {task} cases")
        if task == "math":
            start = FIRST_MATH if remaining_math else 0
            if [r["item_id"] for r in cases[task]] != [f"gsm8k-test-{i:04d}" for i in range(start, start + count)]:
                raise ValueError("wrong GSM8K partition or order")
        summary[task] = {"cases": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if task == "instructions" and summary[task]["sha256"] != INPUT_DIGEST:
            raise ValueError("instruction prompt digest mismatch")
    return cases, summary


def check_batch(items, batch, model, seed, task, *, archived):
    if len(batch) != len(items):
        raise ValueError("incomplete batch")
    for i, (item, row) in enumerate(zip(items, batch, strict=True)):
        expected = {
            "item_id": item["item_id"],
            "recipe": None,
            "model": model,
            "seed": seed,
            "request_seed": seed * 1_000_003 + i,
            "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
        }
        fields = expected.keys() | {"content", "finish_reason", "completion_tokens"}
        graded = task not in GRADED_SEPARATELY
        if archived and graded:
            fields.add("correct")
        if (
            row.keys() != fields
            or any(row[k] != v for k, v in expected.items())
            or type(row["seed"]) is not int
            or type(row["request_seed"]) is not int
            or type(row["completion_tokens"]) is not int
            or not 0 <= row["completion_tokens"] <= 4096
            or not isinstance(row["content"], str)
            or row["finish_reason"] not in ("stop", "length")
        ):
            raise ValueError(f"invalid response for {task} seed {seed} request {i}")
        if graded:
            correct = row["finish_reason"] == "stop" and matches(task, item, row["content"])
            if archived and row["correct"] is not correct:
                raise ValueError("inconsistent stored grade")
            row["correct"] = correct


def collect(out, cases, summary, arm, model, pin, *, archive=None):
    manifest = json.loads((archive / "summary.json").read_text()) if archive is not None else None
    scores = {}
    for task, items in cases.items():
        directory = out / task / arm
        directory.mkdir(parents=True)
        source = archive / task / arm if archive is not None else None
        if source is not None and {p.name for p in source.glob("*.jsonl")} != {f"seed{s}.jsonl" for s in RUN_SEEDS}:
            raise ValueError(f"wrong set of {arm} seed files for {task}")
        prompts = [{"item_id": it["item_id"], "prompt": it["prompt"]} for it in items]
        stats, grades = [], []
        for seed in RUN_SEEDS:
            name = f"seed{seed}.jsonl"
            batch = read_rows(source / name) if source is not None else sample(model, prompts, seed, 4096)
            check_batch(items, batch, model, seed, task, archived=source is not None)
            (directory / name).write_bytes(encode(batch))
            entry = {
                "seed": seed,
                "truncated": sum(r["finish_reason"] == "length" for r in batch),
                "mean_tokens": sum(r["completion_tokens"] for r in batch) / len(batch),
            }
            if task not in GRADED_SEPARATELY:
                grades.append([row["correct"] for row in batch])
                entry["correct"] = sum(grades[-1])
            stats.append(entry)
            logger.info("%s %s %s", arm, task, entry)
        summary[task][arm] = {"model": model, "revision": pin, "per_seed": stats}
        if grades:
            scores[task] = np.array(grades, dtype=int)
            values = scores[task]
            summary[task][arm].update(correct=int(values.sum()), attempts=values.size, rate=float(values.mean()))
        if manifest is not None and any(manifest[task][k] != summary[task][k] for k in ("cases", "sha256", arm)):
            raise ValueError(f"wrong {arm} summary for {task}")
    return scores


def finish(out, summary, trained, base=None):
    if base is not None:
        for task in trained:
            summary[task]["paired"] = paired(trained[task] - base[task])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run(
    out: Path,
    inputs: Path,
    base: str,
    trained: str,
    revision: str | None = None,
    *,
    remaining_math: bool = False,
    instructions: bool = False,
) -> dict:
    if base == trained:
        raise ValueError("expected two checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a new output directory")
    cases, summary = load_cases(inputs, remaining_math=remaining_math, instructions=instructions)
    scores = {}
    for arm, model in (("base", base), ("trained", trained)):
        pin = revision if arm == "trained" else None
        if model == BASE_MODEL:
            pin = BASE_REVISION
        with serve(model, out / f"{arm}.log", pin):
            scores[arm] = collect(out, cases, summary, arm, model, pin)
    return finish(out, summary, scores["trained"], scores["base"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--model-revision", help="commit for the trained model and tokenizer")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--remaining-math", action="store_true", help="evaluate only the remaining GSM8K test rows")
    mode.add_argument("--instructions", action="store_true", help="sample only IFEval prompts")
    args = parser.parse_args()
    run(
        args.out,
        args.inputs,
        args.baseline,
        args.model,
        args.model_revision,
        remaining_math=args.remaining_math,
        instructions=args.instructions,
    )
