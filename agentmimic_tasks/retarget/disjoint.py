"""Pick a held-out retargeting set no model has seen in any form: no item that needs the same map as a training item.

Two items need the same map when they match after dropping link lengths (`pos`, which the rotation score ignores),
renaming every joint and link by position, and rounding axes and quaternions to 0.02 and joint ranges and rest
angles to 0.05 rad (the near-match rule: a tilt within about 1 degree counts as the same map). The set is the first
`n` items of `item_seed`, in generation order, that match no item of the training seeds (`TRAIN_SEEDS`, 100 each)
or of the earlier evaluation seeds. Selection reads no score.
"""

import argparse
import json
import logging
from collections import Counter

from eval import EVAL_SEEDS, TRAIN_SEEDS
from items import Item, generate

logger = logging.getLogger(__name__)

TRAIN_ITEMS_PER_SEED = 100
EVAL_ITEMS_PER_SEED = 60


def _chain_signature(chain: dict) -> list:
    bodies = []
    for body in chain["bodies"]:
        joint = body.get("joint")
        bodies.append(
            {
                "quat": [round(v / 0.02) for v in body["quat"]],
                "joint": None
                if joint is None
                else {
                    "axis": [round(v / 0.02) for v in joint["axis"]],
                    "range": [round(v / 0.05) for v in joint["range"]],
                    "ref": round(joint["ref"] / 0.05),
                },
            }
        )
    return bodies


def map_signature(item: Item) -> str:
    """Name- and length-independent key of the map `item` asks for, with the near-match rounding above."""
    d = item.to_dict()
    return json.dumps([_chain_signature(d["source"]), _chain_signature(d["target"])], sort_keys=True)


def select(item_seed: int, n: int, pool: int) -> list[Item]:
    seen_seeds = [(s, TRAIN_ITEMS_PER_SEED) for s in TRAIN_SEEDS["retarget"]]
    seen_seeds += [(s, EVAL_ITEMS_PER_SEED) for s in EVAL_SEEDS]
    if item_seed in {s for s, _ in seen_seeds}:
        raise SystemExit(f"item seed {item_seed} was already used; pick a new one")
    seen = {map_signature(item) for s, count in seen_seeds for item in generate(s, count)}
    picked = [item for item in generate(item_seed, pool) if map_signature(item) not in seen][:n]
    if len(picked) < n:
        raise SystemExit(f"only {len(picked)} of the first {pool} items are disjoint; raise --pool")
    return picked


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item_seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--pool", type=int, default=600)
    args = parser.parse_args()
    picked = select(args.item_seed, args.n, args.pool)
    last = int(picked[-1].item_id.rsplit("-", 1)[1])
    logger.info("families: %s", dict(Counter(item.recipe.split(":")[0] for item in picked)))
    logger.info("eval.py --item_seed %d --n_items %d --item_ids %s", args.item_seed, last + 1,
                ",".join(item.item_id for item in picked))  # fmt: skip


if __name__ == "__main__":
    main()
