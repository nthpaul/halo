"""Generate, score and audit the held-out full-leg controller edits.

Run model-written code only in a disposable container without credentials or network access.
"""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from prompt_variants import VARIANTS, question
from surgery_harness import score_completion
from surgery_hw import HwItem, generate
from surgery_hw_prompt import render

logger = logging.getLogger(__name__)
ITEM_SEED = 32103
COUNT = 60
RUN_SEEDS = (0, 1, 2)
THRESHOLD = 0.999
MAX_TOKENS = 32000


def problems(seed: int, count: int = COUNT) -> list[HwItem]:
    if seed < 0 or seed in {*range(1, 9), 1000, 1001, 1002, 32101, 32102}:
        raise ValueError("choose a fresh item seed outside training and development")
    if count <= 0:
        raise ValueError("count must be positive")
    pool = generate(seed, max(800, 10 * count))
    items = [item for item in pool if item.network == "g1"][:count]
    if len(items) != count or len({render(item) for item in items}) != count:
        raise ValueError("not enough distinct full G1 prompts")
    return items


def prompt_digest(items: list[HwItem], variant: str = "standard") -> str:
    return hashlib.sha256(
        encode([{"item_id": item.item_id, "prompt": question(item, variant)} for item in items])
    ).hexdigest()


def encode(rows: list[dict]) -> bytes:
    return b"".join(json.dumps(row, allow_nan=False).encode() + b"\n" for row in rows)


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_batch(
    rows: list[dict], items: list[HwItem], seed: int, model: str, *, scored: bool, variant: str = "standard"
) -> None:
    if not rows or len(rows) != len(items):
        raise ValueError("incomplete answer batch")
    for i, (row, item) in enumerate(zip(rows, items, strict=True)):
        expected = {
            "item_id": item.item_id,
            "recipe": item.recipe,
            "model": model,
            "seed": seed,
            "request_seed": seed * 1_000_003 + i,
            "prompt_sha256": hashlib.sha256(question(item, variant).encode()).hexdigest(),
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"mismatched answer at {i}: expected {item.item_id}, seed {seed}, model {model}")
        n = row["completion_tokens"]
        if not isinstance(row["content"], str) or not isinstance(n, int) or not 0 <= n <= MAX_TOKENS:
            raise ValueError(f"invalid completion for {item.item_id}")
        if row["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"unexpected response for {item.item_id}: {row['finish_reason']}")
        if scored and (not 0 <= row["score"] <= 1 or (row["error"] is not None and row["score"] != 0)):
            raise ValueError(f"invalid score for {item.item_id}")


def _execute(job: tuple[HwItem, str, Path]) -> dict:
    item, text, directory = job
    return score_completion(text, item, edit_path=directory / f"{item.item_id}.npz")


def summarize(rows: list[dict]) -> dict:
    scores = [r["score"] for r in rows]
    passed = sum(score > THRESHOLD for score in scores)
    return {
        "answers": len(rows),
        "passed": passed,
        "pass_rate": passed / len(rows),
        "mean_score": sum(scores) / len(rows),
        "mean_completion_tokens": sum(r["completion_tokens"] for r in rows) / len(rows),
        "errors": sum(r["error"] is not None for r in rows),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
    }


def score_batch(
    rows: list[dict],
    items: list[HwItem],
    seed: int,
    model: str,
    out: Path,
    *,
    edits: Path | None = None,
    variant: str = "standard",
) -> list[dict]:
    check_batch(rows, items, seed, model, scored=False, variant=variant)
    directory = edits if edits is not None else out / "edits"
    out.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True)
    jobs = [(item, row["content"], directory) for item, row in zip(items, rows, strict=True)]
    with ProcessPoolExecutor(max_workers=min(12, len(jobs))) as pool:
        results = [{**row, **score} for row, score in zip(rows, pool.map(_execute, jobs), strict=True)]
    check_batch(results, items, seed, model, scored=True, variant=variant)
    expected = {r["item_id"] for r in results if r["error"] is None}
    if {file.stem for file in directory.glob("*.npz")} != expected:
        raise ValueError("every executable, correctly shaped edit must have a saved controller")
    (out / "answers.jsonl").write_bytes(encode(results))
    summary = {"model": model, "seed": seed, **summarize(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("%s", json.dumps(summary))
    return results


def paired(difference: np.ndarray) -> dict:
    """Shape (sampling runs, items). The resampling unit is a complete problem."""
    by_item = difference.mean(axis=0)
    trials = np.random.default_rng(0).choice(by_item, (10000, by_item.size)).mean(axis=1)
    return {
        "delta": float(by_item.mean()),
        "interval_95": np.percentile(trials, [2.5, 97.5]).tolist(),
        "problems_up": int((by_item > 0).sum()),
        "problems_down": int((by_item < 0).sum()),
        "problems_tied": int((by_item == 0).sum()),
    }


def compare(
    root: Path,
    items: list[HwItem],
    seeds: tuple[int, ...] = RUN_SEEDS,
    *,
    expected_models: dict[str, str],
    variant: str = "standard",
) -> dict:
    arms = {}
    models = {}
    report = {
        "variant": variant,
        "prompts_sha256": prompt_digest(items, variant),
        "items": len(items),
        "seeds": list(seeds),
    }
    for arm in ("base", "trained"):
        batches = [read_rows(root / arm / f"seed{seed}/answers.jsonl") for seed in seeds]
        model = expected_models[arm]
        models[arm] = model
        for seed, batch in zip(seeds, batches, strict=True):
            check_batch(batch, items, seed, model, scored=True, variant=variant)
        arms[arm] = batches
        all_rows = [row for batch in batches for row in batch]
        report[arm] = {
            "model": model,
            **summarize(all_rows),
            "per_seed": [summarize(batch) for batch in batches],
            "per_recipe": {
                recipe: summarize([row for row in all_rows if row["recipe"] == recipe])
                for recipe in sorted({item.recipe for item in items})
            },
        }
    if models["base"] == models["trained"]:
        raise ValueError("expected two distinct models")
    for metric in ("pass_rate", "score", "completion_tokens"):
        matrices = {}
        for arm, batches in arms.items():
            key = "score" if metric == "pass_rate" else metric
            values = np.array([[row[key] for row in batch] for batch in batches])
            matrices[arm] = (values > THRESHOLD).astype(int) if metric == "pass_rate" else values
        report[metric] = paired(matrices["trained"] - matrices["base"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--item-seed", type=int, default=ITEM_SEED)
    parser.add_argument("--compare", action="store_true", help="check both scored arms and print the paired analysis")
    parser.add_argument("--variant", choices=VARIANTS, default="standard")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--trained-model", help="required with --compare, exact model argument used for inference")
    args = parser.parse_args()
    selected = problems(args.item_seed)
    if args.compare:
        if not args.trained_model:
            parser.error("supply the expected checkpoint with --trained-model")
        identities = {"base": args.base_model, "trained": args.trained_model}
        print(json.dumps(compare(args.out, selected, expected_models=identities, variant=args.variant), indent=2))  # noqa: T201
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "items.jsonl").open("xb") as stream:
            stream.write(encode([it.to_dict() for it in selected]))
        print(prompt_digest(selected, args.variant))  # noqa: T201
