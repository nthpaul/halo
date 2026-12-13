"""Score both checkpoints and a worked example on new G1 manuals with a 4,096-token limit.

Run only inside the isolated environment described in competition/TRANSFER.md.
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path

from prompt_variants import question
from transfer import RUN_SEEDS, compare, encode, problems, prompt_digest, read_rows, score_batch, summarize
from transfer_eval import BASE_MODEL, BASE_REVISION, sample, serve

LIMIT = 4096
FRESH_SEED = 32104
DIGESTS = {
    "standard": "4ee11d7f9b1f65e4d2046398c3e41d8494a57ba4354aed53450857e428d9fdf4",
    "example": "1b28607227d07ceca59a2e0dc0104dd2c11ef21ae6f6268561b2afbc141ffa30",
}


def locked_items():
    items = problems(FRESH_SEED)
    if any(prompt_digest(items, v) != digest for v, digest in DIGESTS.items()):
        raise ValueError("unexpected prompts or order")
    return items


def generate(model, revision, items, folder, variant):
    prompts = [{"item_id": it.item_id, "recipe": it.recipe, "prompt": question(it, variant)} for it in items]
    for seed in RUN_SEEDS:
        directory = folder / f"seed{seed}"
        directory.mkdir(parents=True)
        start = time.monotonic()
        rows = sample(model, prompts, seed, LIMIT)
        elapsed = time.monotonic() - start
        if any(not 0 <= r["completion_tokens"] <= LIMIT for r in rows):
            raise ValueError("invalid token count")
        timing = {
            "model": model,
            "revision": revision,
            "variant": variant,
            "seed": seed,
            "seconds": elapsed,
            "prompts_sha256": DIGESTS[variant],
            "temperature": 1.0,
            "reasoning_effort": "low",
            "max_tokens": LIMIT,
        }
        (directory / "raw.jsonl").write_bytes(encode(rows))
        (directory / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        logging.info("%s", json.dumps(timing))


def run(model: str, revision: str, out: Path):
    if model == BASE_MODEL or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a different pinned checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    items = locked_items()
    (out / "items.jsonl").write_bytes(encode([it.to_dict() for it in items]))
    groups = [
        (BASE_MODEL, BASE_REVISION, [("base", "standard"), ("example", "example")]),
        (model, revision, [("trained", "standard")]),
    ]
    for checkpoint, sha, arms in groups:
        with serve(checkpoint, out / (arms[0][0] + ".log"), sha):
            for arm, variant in arms:
                generate(checkpoint, sha, items, out / arm, variant)
    outcomes = {}
    for checkpoint, sha, arms in groups:
        for arm, variant in arms:
            results = []
            for seed in RUN_SEEDS:
                directory = out / arm / f"seed{seed}"
                raw = read_rows(directory / "raw.jsonl")
                results.extend(score_batch(raw, items, seed, checkpoint, directory, variant=variant))
            outcomes[arm] = {"model": checkpoint, "revision": sha, "variant": variant, **summarize(results)}
    paired = compare(out, items, expected_models={"base": BASE_MODEL, "trained": model})
    report = {
        **paired,
        "example": outcomes["example"],
        "item_seed": FRESH_SEED,
        "max_tokens": LIMIT,
        "base_revision": BASE_REVISION,
        "trained_revision": revision,
        "example_sha256": DIGESTS["example"],
    }
    (out / "paired.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.model_revision, args.out), indent=2))  # noqa: T201
