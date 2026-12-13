"""Build code-only Halo rows from four base answers per synthetic hardware problem.

Only six- and ten-joint examples qualify. Keep the shortest final answer scoring above 0.999.
Record the item and sample IDs separately so verification can rerun the actual program.
"""

import argparse
import gzip
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from surgery_harness import extract_code
from surgery_hw import HwItem, generate
from surgery_hw_prompt import render
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

SEEDS = range(1, 5)
SAMPLES = 4
EXACT = 0.999


def training_item(item: HwItem) -> bool:
    return item.network != "g1" and len(item.source.joints) in {6, 10}


def select_answer(answers: list[dict], tokenizer: Tokenizer) -> dict | None:
    if sorted(row["sample"] for row in answers) != list(range(SAMPLES)):
        raise ValueError("expected exactly one answer per sample index")
    complete = [r for r in answers if r["finish_reason"] == "stop" and r["score"] > EXACT and not r["error"]]
    return min(
        complete,
        key=lambda r: (len(tokenizer.encode(r["content"], add_special_tokens=False).ids), r["sample"]),
        default=None,
    )


def build(source: Path, tokenizer: Tokenizer) -> tuple[list[dict], list[dict]]:
    train, provenance = [], []
    for seed in SEEDS:
        items = generate(seed, 100)
        answers = defaultdict(list)
        with gzip.open(source / f"seed{seed}-scored.jsonl.gz", "rt") as stream:
            for line in stream:
                answer = json.loads(line)
                if answer["item_seed"] != seed:
                    raise ValueError(f"wrong seed in seed{seed}")
                answers[answer["item_id"]].append(answer)
        for item in items:
            if not training_item(item):
                continue
            candidates = answers[item.item_id]
            if any(r["recipe"] != item.recipe for r in candidates):
                raise ValueError(f"recipe mismatch for {item.item_id}")
            answer = select_answer(candidates, tokenizer)
            if answer is None:
                continue
            code = extract_code(answer["content"])
            if not code:
                raise ValueError(f"missing program for {item.item_id}")
            prompt = render(item)
            train.append(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": f"```python\n{code.rstrip()}\n```"},
                    ],
                    "reasoning_effort": "low",
                }
            )
            provenance.append(
                {
                    "id": item.item_id,
                    "sample": answer["sample"],
                    "score": answer["score"],
                    "joints": len(item.source.joints),
                    "recipe": item.recipe,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
            )
    if not train or len({r["prompt_sha256"] for r in provenance}) != len(train):
        raise ValueError("empty dataset or duplicate prompts")
    return train, provenance


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path, help="Inkling-2-Mini tokenizer.json")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, provenance = build(args.source, Tokenizer.from_file(str(args.tokenizer)))
    args.out.mkdir(parents=True, exist_ok=True)
    for file, records in [("train", rows), ("provenance", provenance)]:
        (args.out / f"{file}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    logger.info("%d examples: %s", len(rows), Counter((r["joints"], r["recipe"]) for r in provenance))


if __name__ == "__main__":
    main()
