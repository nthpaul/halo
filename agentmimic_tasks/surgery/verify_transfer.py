"""Re-run selected final answers with the grading harness. Only run inside a disposable, offline container."""

import argparse
import hashlib
import json
import logging
from functools import cache
from pathlib import Path

from build_transfer import EXACT, SEEDS, training_item
from surgery_harness import score_completion
from surgery_hw import generate
from surgery_hw_prompt import render

logger = logging.getLogger(__name__)


@cache
def training_items():
    return {item.item_id: item for seed in SEEDS for item in generate(seed, 100) if training_item(item)}


def verify(path: Path) -> None:
    seen = set()
    scores = []
    with (path / "train.jsonl").open() as train, (path / "provenance.jsonl").open() as source:
        for example, origin in zip(train, source, strict=True):
            row, info = json.loads(example), json.loads(origin)
            item = training_items()[info["id"]]
            prompt = render(item)
            user, assistant = row["messages"]
            if user != {"role": "user", "content": prompt} or assistant["role"] != "assistant":
                raise ValueError(f"{item.item_id}: message mismatch")
            if hashlib.sha256(prompt.encode()).hexdigest() != info["prompt_sha256"] or prompt in seen:
                raise ValueError(f"{item.item_id}: wrong or repeated prompt")
            seen.add(prompt)
            result = score_completion(assistant["content"], item)
            if result["error"] or not result["score"] > EXACT:
                raise ValueError(f"{item.item_id}: {result}")
            scores.append(result["score"])
    logger.info("%d unique prompts, minimum score %.10f", len(scores), min(scores))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
