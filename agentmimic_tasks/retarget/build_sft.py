"""Build SFT rows from scored answers: per item, the shortest answer among those scoring at least --min_score.

Reads *-scored.jsonl files (rows with item_id, item_seed, content, reasoning, score) and writes Halo chat rows:
{"messages": [user prompt, assistant with reasoning_content and content], "reasoning_effort": <level>}.
Answers come from the task's TRAIN_SEEDS (eval.py), so eval.py refuses those seeds when scoring; eval seeds are refused
here, and so is any training item whose prompt repeats an eval item's.
"""

import argparse
import collections
import json
import logging
from pathlib import Path

from eval import EVAL_SEEDS, TASKS

EVAL_ITEMS = 60  # the largest eval size; generate(seed, n) is a prefix of generate(seed, EVAL_ITEMS)

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", nargs="+", help="scored answer files")
    parser.add_argument("--task", choices=sorted(TASKS), default="retarget")
    parser.add_argument("--n_items", type=int, required=True, help="items per seed, as sampled")
    parser.add_argument("--max_tokens", type=int, default=0, help="drop answers longer than this (0: keep all)")
    parser.add_argument("--min_score", type=float, default=0.9)
    parser.add_argument("--per_item", type=int, default=1, help="answers kept per item")
    parser.add_argument(
        "--easy_families",
        default="rename,flip,offset",
        help="families that keep one answer per item (comma-separated)",
    )
    parser.add_argument("--hard_rate", type=float, default=-1.0, help="items solved at most this often are hard")
    parser.add_argument("--hard_per_item", type=int, default=1, help="answers kept per hard item")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    by_item = collections.defaultdict(list)
    attempts, solved = collections.Counter(), collections.Counter()
    for path in args.scored:
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            key = (row["item_seed"], row["item_id"])
            attempts[key] += 1
            solved[key] += row["score"] >= args.min_score and row["finish_reason"] == "stop"
            too_long = args.max_tokens and row["completion_tokens"] > args.max_tokens
            if row["score"] >= args.min_score and row["finish_reason"] == "stop" and row["reasoning"] and not too_long:
                by_item[key].append(row)
    generate, _, render, _ = TASKS[args.task]
    if set(EVAL_SEEDS) & {seed for seed, _ in by_item}:
        raise SystemExit(f"answers come from eval item seeds {sorted(EVAL_SEEDS)}; train on other seeds")
    items = {}
    for seed in {seed for seed, _ in by_item}:
        items |= {(seed, item.item_id): item for item in generate(seed, args.n_items)}
    held_out = {render(item) for seed in EVAL_SEEDS for item in generate(seed, EVAL_ITEMS)}
    overlap = [key for key, item in items.items() if render(item) in held_out]
    if overlap:
        raise SystemExit(f"{len(overlap)} training items repeat an eval item, e.g. {overlap[0]}")

    easy = set(args.easy_families.split(","))
    families = collections.Counter()
    rows = []
    for key, answers in sorted(by_item.items()):
        keep = 1 if answers[0]["recipe"].split(":")[0] in easy else args.per_item
        if solved[key] / attempts[key] <= args.hard_rate:
            keep = max(keep, args.hard_per_item)
            families["hard items"] += 1
        for answer in sorted(answers, key=lambda a: a["completion_tokens"])[:keep]:
            assistant = {"role": "assistant", "reasoning_content": answer["reasoning"], "content": answer["content"]}
            rows.append({
                "messages": [{"role": "user", "content": render(items[key])}, assistant],
                "reasoning_effort": args.effort,
            })  # fmt: skip
            families[answer["recipe"].split(":")[0]] += 1
    Path(args.out).write_text("".join(json.dumps(row) + "\n" for row in rows))
    logger.info("%d rows from %d items; by family %s", len(rows), len(by_item), dict(families))


if __name__ == "__main__":
    main()
