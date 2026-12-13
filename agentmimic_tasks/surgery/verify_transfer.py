"""Re-run selected final answers with the grading harness. Only run inside a disposable, offline container."""

import argparse
import hashlib
import json
import logging
from functools import cache
from pathlib import Path

from by_name import training_prompt
from surgery_harness import score_completion
from surgery_hw_prompt import render
from teach_edits import source_items
from transfer import THRESHOLD

logger = logging.getLogger(__name__)


@cache
def training_items():
    return {item.item_id: item for item in source_items(extended=True)}


def verify(path: Path, *, expected_rows: int | None = None, by_name: bool = False) -> None:
    seen = set()
    scores = []
    with (path / "train.jsonl").open() as train, (path / "provenance.jsonl").open() as source:
        for example, origin in zip(train, source, strict=True):
            row, info = json.loads(example), json.loads(origin)
            item = training_items()[info["id"]]
            prompt = training_prompt(item) if by_name else render(item)
            user, assistant = row["messages"]
            if user != {"role": "user", "content": prompt} or assistant["role"] != "assistant":
                raise ValueError(f"{item.item_id}: message mismatch")
            if hashlib.sha256(prompt.encode()).hexdigest() != info["prompt_sha256"] or prompt in seen:
                raise ValueError(f"{item.item_id}: wrong or repeated prompt")
            seen.add(prompt)
            result = score_completion(assistant["content"], item)
            if result["error"] or not result["score"] > THRESHOLD:
                raise ValueError(f"{item.item_id}: {result}")
            scores.append(result["score"])
    if expected_rows is not None and len(scores) != expected_rows:
        raise ValueError(f"expected {expected_rows} verified training examples, got {len(scores)}")
    logger.info("%d unique prompts, minimum score %.10f", len(scores), min(scores))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--by-name", action="store_true", help="verify the shuffled calibration curriculum")
    args = parser.parse_args()
    verify(args.directory, expected_rows=args.rows, by_name=args.by_name)
