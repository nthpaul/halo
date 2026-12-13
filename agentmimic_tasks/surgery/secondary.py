"""Run matched diagnosis and general-skill checks using frozen prompts. Diagnosis scoring is separate."""

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
from transfer import RUN_SEEDS, encode, paired, read_rows
from transfer_eval import BASE_MODEL, BASE_REVISION, sample, serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "general"))
from retention import matches  # noqa: E402

logger = logging.getLogger(__name__)
COUNTS = {"diagnosis": 72, "math": 200, "science": 100, "tools": 60}


def run(out: Path, inputs: Path, base: str, trained: str, revision: str | None = None) -> dict:
    if base == trained:
        raise ValueError("expected two checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a new output directory")
    cases, summary = {}, {}
    for task, count in COUNTS.items():
        path = inputs / f"{task}.jsonl"
        cases[task] = read_rows(path)
        if len(cases[task]) != count or len({r["item_id"] for r in cases[task]}) != count:
            raise ValueError(f"expected {count} distinct {task} cases")
        summary[task] = {"cases": count, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for arm, model in (("base", base), ("trained", trained)):
        pin = revision if arm == "trained" else None
        if model == BASE_MODEL:
            pin = BASE_REVISION
        with serve(model, out / f"{arm}.log", pin):
            for task, items in cases.items():
                directory = out / task / arm
                directory.mkdir(parents=True)
                prompts = [{"item_id": it["item_id"], "prompt": it["prompt"]} for it in items]
                stats = []
                for seed in RUN_SEEDS:
                    batch = sample(model, prompts, seed, 4096)
                    if len(batch) != len(items):
                        raise ValueError("incomplete batch")
                    for item, row in zip(items, batch, strict=True):
                        if row["item_id"] != item["item_id"] or row["finish_reason"] not in ("stop", "length"):
                            raise ValueError("inconsistent response")
                        if task != "diagnosis":
                            row["correct"] = row["finish_reason"] == "stop" and matches(task, item, row["content"])
                    (directory / f"seed{seed}.jsonl").write_bytes(encode(batch))
                    entry = {
                        "seed": seed,
                        "truncated": sum(r["finish_reason"] == "length" for r in batch),
                        "mean_tokens": sum(r["completion_tokens"] for r in batch) / len(batch),
                    }
                    if task != "diagnosis":
                        entry["correct"] = sum(row["correct"] for row in batch)
                    stats.append(entry)
                    logger.info("%s %s %s", arm, task, entry)
                summary[task][arm] = {"model": model, "revision": pin, "per_seed": stats}
    for task in set(COUNTS) - {"diagnosis"}:
        scores = {}
        for arm in ("base", "trained"):
            batches = [read_rows(out / task / arm / f"seed{s}.jsonl") for s in RUN_SEEDS]
            scores[arm] = np.array([[r["correct"] for r in batch] for batch in batches], dtype=int)
            summary[task][arm].update(
                correct=int(scores[arm].sum()), attempts=scores[arm].size, rate=float(scores[arm].mean())
            )
        summary[task]["paired"] = paired(scores["trained"] - scores["base"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--model-revision", help="commit for the trained model and tokenizer")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.out, args.inputs, args.baseline, args.model, args.model_revision)
