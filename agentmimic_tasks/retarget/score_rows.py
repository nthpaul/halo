"""Score answer rows from stdin (JSONL with item_id, item_seed, content) and print them with score and error.

All rows must share one item_seed; items are rebuilt with generate(item_seed, n_items).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from harness import score_completion
from items import Item, generate


def _score(job: tuple[str, dict]) -> dict:
    content, item_dict = job
    return score_completion(content, Item.from_dict(item_dict))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_items", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    seeds = {row["item_seed"] for row in rows}
    if len(seeds) != 1:
        raise SystemExit(f"rows span item seeds {sorted(seeds)}; score one seed at a time")
    items = {item.item_id: item.to_dict() for item in generate(seeds.pop(), args.n_items)}
    with ProcessPoolExecutor() as pool:
        scores = list(pool.map(_score, [(row["content"], items[row["item_id"]]) for row in rows]))
    for row, score in zip(rows, scores, strict=True):
        sys.stdout.write(json.dumps({**row, **score}) + "\n")


if __name__ == "__main__":
    main()
