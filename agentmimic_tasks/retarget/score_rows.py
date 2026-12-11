"""Score answer rows from stdin (JSONL with item_id, item_seed, content) and print them with score and error.

All rows must share one item_seed; items are rebuilt with the task's generate(item_seed, n_items).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor

from eval import TASKS


def _score(job: tuple[str, str, dict]) -> dict:
    task, content, item_dict = job
    _, from_dict, _, score = TASKS[task]
    return score(content, from_dict(item_dict))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_items", type=int, required=True)
    parser.add_argument("--task", choices=sorted(TASKS), default="retarget")
    args = parser.parse_args()
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    seeds = {row["item_seed"] for row in rows}
    if len(seeds) != 1:
        raise SystemExit(f"rows span item seeds {sorted(seeds)}; score one seed at a time")
    generate = TASKS[args.task][0]
    items = {item.item_id: item.to_dict() for item in generate(seeds.pop(), args.n_items)}
    with ProcessPoolExecutor() as pool:
        scores = list(pool.map(_score, [(args.task, row["content"], items[row["item_id"]]) for row in rows]))
    for row, score in zip(rows, scores, strict=True):
        sys.stdout.write(json.dumps({**row, **score}) + "\n")


if __name__ == "__main__":
    main()
