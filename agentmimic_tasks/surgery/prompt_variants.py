"""Different presentations of the same controller problem. They keep the same scorer."""

from functools import cache

from layout_challenge import as_notes, manual, presentation
from surgery_hw import HwItem, generate
from surgery_hw_prompt import render
from teach_edits import worked_example

VARIANTS = ("standard", "example", "notes", "mixed")


@cache
def example() -> str:
    """First single-ankle linkage example from training seed 1, fixed independently of test outcomes."""
    item = next(it for it in generate(1, 100) if it.recipe == "synthetic:linkage" and len(it.source.joints) == 6)
    return (
        "Here is one solved example on a different, smaller controller.\n\n"
        + render(item)
        + "\n\nExample solution\n```python\n"
        + worked_example(item)
        + "\n```\n\nNow solve the following new task. Use its own dimensions, wiring and numerical values.\n\n"
    )


def question(item: HwItem, variant: str = "standard") -> str:
    if variant == "mixed":
        return manual(item, presentation(item.item_id))
    original = render(item)
    if variant == "standard":
        return original
    if variant == "notes":
        return as_notes(original)
    if variant == "example":
        return example() + original
    raise ValueError(f"unknown prompt variant: {variant}")
