"""Prepare Google's complete IFEval prompt set and grade responses with its strict reference checker.

Use an isolated CPU environment for grading. No generated code runs. See competition/TRANSFER.md.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from transfer import RUN_SEEDS, encode, paired, read_rows

SOURCE = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"
SOURCE_DIGEST = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
INPUT_DIGEST = "777954f95e45a1e014fc9467f26a26309ba11e8ddae2e76d0c278a7ed62fcbaf"
PROMPTS = 541
CONSTRAINTS = 834


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def prompts(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_DIGEST:
        raise ValueError("wrong IFEval release or file contents")
    inputs = [{"item_id": f"if-{r['key']}", "prompt": r["prompt"]} for r in read_rows(path)]
    data = encode(inputs)
    if len(inputs) != PROMPTS or hashlib.sha256(data).hexdigest() != INPUT_DIGEST:
        raise ValueError("IFEval prompt digest mismatch")
    return data


def evaluate_one(item, row, seed, position, model, strict):
    if (
        row["item_id"] != f"if-{item.key}"
        or row["prompt_sha256"] != digest(item.prompt)
        or row["seed"] != seed
        or row["request_seed"] != seed * 1_000_003 + position
        or row["model"] != model
        or row["finish_reason"] not in ("length", "stop")
        or type(row["completion_tokens"]) is not int
        or not 0 <= row["completion_tokens"] <= 4096
    ):
        raise ValueError("response does not match the frozen request")
    grade = strict(item, {item.prompt: row["content"]})
    flags = grade.follow_instruction_list
    if len(flags) != len(item.instruction_id_list) or all(flags) != grade.follow_all_instructions:
        raise ValueError("invalid strict grade")
    public = ("item_id", "prompt_sha256", "seed", "request_seed", "finish_reason", "completion_tokens")
    return {
        **{k: row[k] for k in public},
        "answer_sha256": digest(row["content"]),
        "constraints": item.instruction_id_list,
        "met": flags,
        "correct": all(flags),
    }


def totals(rows):
    return {
        "attempts": len(rows),
        "correct": sum(r["correct"] for r in rows),
        "instructions": sum(len(r["met"]) for r in rows),
        "instructions_met": sum(sum(r["met"]) for r in rows),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
        "complete_correct": sum(r["correct"] and r["finish_reason"] == "stop" for r in rows),
        "mean_tokens": sum(r["completion_tokens"] for r in rows) / len(rows),
    }


def grade(source, run, out):
    import langdetect  # noqa: PLC0415
    from instruction_following_eval import evaluation_lib  # noqa: PLC0415

    prompts(source)
    reference = evaluation_lib.read_prompt_list(str(source))
    manifest = json.loads((run / "summary.json").read_text())["instructions"]
    if manifest["sha256"] != INPUT_DIGEST or manifest["cases"] != PROMPTS:
        raise ValueError("wrong IFEval requests")
    report = {"source": SOURCE, "sha256": INPUT_DIGEST, "cases": PROMPTS}
    records, matrices = [], {}
    langdetect.DetectorFactory.seed = 0
    for arm in ("base", "trained"):
        expected = manifest[arm]
        batches, stats = [], []
        for seed in RUN_SEEDS:
            random.seed(0)
            responses = read_rows(run / "instructions" / arm / f"seed{seed}.jsonl")
            batch = [
                evaluate_one(item, row, seed, i, expected["model"], evaluation_lib.test_instruction_following_strict)
                for i, (item, row) in enumerate(zip(reference, responses, strict=True))
            ]
            metrics = {"seed": seed, **totals(batch)}
            if metrics["instructions"] != CONSTRAINTS or any(
                metrics[k] != v for k, v in expected["per_seed"][seed].items()
            ):
                raise ValueError("inconsistent instruction scores or batch metadata")
            batches.append(batch)
            stats.append(metrics)
        attempts = [row for batch in batches for row in batch]
        records.extend({"arm": arm, **row} for row in attempts)
        report[arm] = {**expected, "per_seed": stats, **totals(attempts)}
        matrices[arm] = np.array([[r["correct"] for r in batch] for batch in batches], dtype=int)
    report["paired"] = paired(matrices["trained"] - matrices["base"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "attempts.jsonl").write_bytes(encode(records))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="the original input_data.jsonl")
    parser.add_argument("out", type=Path)
    parser.add_argument("--grade", type=Path, help="directory written by secondary.py --instructions")
    args = parser.parse_args()
    if args.grade:
        grade(args.source, args.grade, args.out)
    else:
        data = prompts(args.source)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "instructions.jsonl").write_bytes(data)
