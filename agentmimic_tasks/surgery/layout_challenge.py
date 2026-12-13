"""Four presentations of the same fresh G1 hardware, with a single ordered input digest."""

import hashlib
from itertools import count

from prompt_variants import question
from surgery_hw import HwItem
from transfer import encode, problems

DRAW = 32106
ARMS = ("standard", "shuffled", "notes", "field")
PROMPTS_SHA256 = "a31f14d3e630a3cb4a9f6ed73d720d2d9ac6808b14cb71111a209243d5f2d191"
HOME = "\n\nhome (rad) and physical standing angle (rad) per joint:\n"


def _shuffled(item_id: str, rows: list[str]) -> list[str]:
    """Seed the permutation by ID alone, moving every row and excluding full reversal."""
    if len(rows) < 3:
        raise ValueError("a non-reversed derangement needs at least three rows")
    for nonce in count():
        keys = [hashlib.sha256(f"{item_id}/{nonce}/{k}".encode()).digest() for k in range(len(rows))]
        order = sorted(range(len(rows)), key=keys.__getitem__)
        if order != list(reversed(range(len(rows)))) and all(i != k for i, k in enumerate(order)):
            return [rows[k] for k in order]


def _field(table: str, n: int) -> str:
    """Print one wiring label per motor in port order, preserving the displayed precision."""
    rows = table.splitlines()[2:]
    if len(rows) != n:
        raise ValueError("expected one motor per port")
    labels = ["Robot B motor table. Index k sets the order of every per-motor block."]
    for i, row in enumerate(rows):
        k, motor, drives, coefficients, gear, counts = row.split(" | ")
        if k != str(i):
            raise ValueError("motor ports out of order")
        labels.append(f"[k={k}] {motor}   gear={gear}   encoder={counts} counts per motor revolution")
        labels.append(f"    -> {drives}   {coefficients}")
    return "\n".join(labels)


def manual(item: HwItem, arm: str) -> str:
    """Render the same home permutation in shuffled and field so that only the motor map differs."""
    if arm in ("standard", "notes"):
        return question(item, arm)
    if arm not in ("shuffled", "field"):
        raise ValueError(f"unknown manual format: {arm}")
    before, rest = question(item, "standard").split(HOME)
    homes, after = rest.split("\n\n", 1)
    rows = homes.splitlines()
    if len(rows) != len(item.target.joints):
        raise ValueError("expected one named angle pair per joint")
    if arm == "field":
        start, motors = before.rsplit("\n\n", 1)
        before = start + "\n\n" + _field(motors, len(rows))
    return before + HOME + "\n".join(_shuffled(item.item_id, rows)) + "\n\n" + after


def prompts(items: list[HwItem], arm: str) -> list[dict[str, str]]:
    return [{"item_id": it.item_id, "recipe": it.recipe, "prompt": manual(it, arm)} for it in items]


def locked_items() -> list[HwItem]:
    """Verify the exact arm-major sequence of model inputs before returning the scoring items."""
    items = problems(DRAW)
    payload = b"".join(encode(prompts(items, arm)) for arm in ARMS)
    if hashlib.sha256(payload).hexdigest() != PROMPTS_SHA256:
        raise ValueError("manuals or order changed")
    return items
