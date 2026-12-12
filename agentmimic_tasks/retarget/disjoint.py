"""Pick a held-out retargeting set by a heuristic: skip any item whose map is near one already seen.

An item's map is its two chains with link lengths (`pos`, which the rotation score ignores) and all names dropped.
Two maps are near when their chains have the same structure (joint count and order of jointed bodies) and every
axis and quaternion component differs by at most 0.02 and every range limit and rest angle by at most 0.05 rad
(a hip tilt within about 1 degree is near). The set is the first `n` items of `item_seed`, in generation order, not
near any item of the training seeds (`TRAIN_SEEDS`, 100 each), the earlier evaluation seeds, or an earlier pick.
Selection reads no score.
"""

import argparse
import logging
from collections import Counter, defaultdict

import numpy as np
from eval import EVAL_SEEDS, TRAIN_SEEDS
from items import Item, generate

logger = logging.getLogger(__name__)

TRAIN_ITEMS_PER_SEED = 100
EVAL_ITEMS_PER_SEED = 60
UNIT_TOLERANCE = 0.02
ANGLE_TOLERANCE = 0.05


def _map_parts(item: Item) -> tuple[tuple, np.ndarray, np.ndarray]:
    """(structure, unit components, angles in rad) of the map `item` asks for."""
    structure, units, angles = [], [], []
    for chain in (item.source, item.target):
        structure.append(tuple(body.joint is not None for body in chain.bodies))
        for body in chain.bodies:
            units += body.quat
            if body.joint is not None:
                units += body.joint.axis
                angles += [*body.joint.range, body.joint.ref]
    return tuple(structure), np.array(units), np.array(angles)


class MapIndex:
    """Maps seen so far, grouped by structure; `near` checks the componentwise tolerances against all of them."""

    def __init__(self) -> None:
        self._units: dict[tuple, list[np.ndarray]] = defaultdict(list)
        self._angles: dict[tuple, list[np.ndarray]] = defaultdict(list)

    def add(self, item: Item) -> None:
        structure, units, angles = _map_parts(item)
        self._units[structure].append(units)
        self._angles[structure].append(angles)

    def near(self, item: Item) -> bool:
        structure, units, angles = _map_parts(item)
        if not self._units[structure]:
            return False
        unit_gap = np.abs(np.stack(self._units[structure]) - units).max(axis=1)
        angle_gap = np.abs(np.stack(self._angles[structure]) - angles).max(axis=1)
        return bool(((unit_gap <= UNIT_TOLERANCE) & (angle_gap <= ANGLE_TOLERANCE)).any())


def select(item_seed: int, n: int, pool: int) -> list[Item]:
    seen_seeds = [(s, TRAIN_ITEMS_PER_SEED) for s in TRAIN_SEEDS["retarget"]]
    seen_seeds += [(s, EVAL_ITEMS_PER_SEED) for s in EVAL_SEEDS]
    if item_seed in {s for s, _ in seen_seeds}:
        raise SystemExit(f"item seed {item_seed} was already used; pick a new one")
    index = MapIndex()
    for s, count in seen_seeds:
        for item in generate(s, count):
            index.add(item)
    picked = []
    for item in generate(item_seed, pool):
        if len(picked) == n:
            break
        if not index.near(item):
            picked.append(item)
            index.add(item)
    if len(picked) < n:
        raise SystemExit(f"only {len(picked)} of the first {pool} items are disjoint; raise --pool")
    return picked


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item_seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--pool", type=int, default=1200)
    args = parser.parse_args()
    picked = select(args.item_seed, args.n, args.pool)
    last = int(picked[-1].item_id.rsplit("-", 1)[1])
    logger.info("families: %s", dict(Counter(item.recipe.split(":")[0] for item in picked)))
    logger.info("eval.py --item_seed %d --n_items %d --item_ids %s", args.item_seed, last + 1,
                ",".join(item.item_id for item in picked))  # fmt: skip


if __name__ == "__main__":
    main()
