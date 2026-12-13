"""Two explicit controls for the original question. Neither changes what is scored."""

from functools import cache

from surgery_hw import HwItem, generate
from surgery_hw_prompt import render

VARIANTS = ("standard", "example", "notes")


def as_notes(prompt: str) -> str:
    """Keep motor indices in order, change the presentation and reverse the named zero-position rows."""
    start, separator, rest = prompt.partition("Motors, in robot B's order")
    if not separator:
        raise ValueError("no motor section")
    table, rest = rest.split("\n\n", 1)
    notes = []
    for idx, row in enumerate(table.splitlines()[2:]):
        number, motor, joint, coefficients, gear, counts = row.split(" | ")
        if int(number) != idx:
            raise ValueError("unexpected motor index")
        notes.append(f"Port {number} ({motor}): {counts} counts/rev, gear {gear}. Drives {joint}, {coefficients}.")
    homes, rest = rest.split("\n\n", 1)
    header, *values = homes.splitlines()
    if len(values) != len(notes):
        raise ValueError("expected a named zero for each joint")
    return (
        start
        + "Robot B's motor ports. Use the listed port order for every per-motor array.\n"
        + "\n".join(notes)
        + "\n\n"
        + header
        + "\n"
        + "\n".join(reversed(values))
        + "\n\n"
        + rest
    )


@cache
def example() -> str:
    """First single-ankle linkage example from training seed 1, fixed independently of test outcomes."""
    from teach_edits import worked_example  # noqa: PLC0415 - only the example condition loads the teacher

    item = next(it for it in generate(1, 100) if it.recipe == "synthetic:linkage" and len(it.source.joints) == 6)
    return (
        "Here is one solved example on a different, smaller controller.\n\n"
        + render(item)
        + "\n\nExample solution\n```python\n"
        + worked_example(item)
        + "\n```\n\nNow solve the following new task. Use its own dimensions, wiring and numerical values.\n\n"
    )


def question(item: HwItem, variant: str = "standard") -> str:
    original = render(item)
    if variant == "standard":
        return original
    if variant == "notes":
        return as_notes(original)
    if variant == "example":
        return example() + original
    raise ValueError(f"unknown prompt variant: {variant}")
