"""Teach a controller to look up calibration values by joint name on smaller synthetic problems."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from logic_first import logic_first
from surgery_hw_prompt import render
from surgery_task import STANCE
from teach_edits import source_items, worked_example


def presentation(item):
    """Two independent draws per manual, fixed by its ID. Preserve the order of the motor ports."""
    seed = hashlib.sha256(("calibration-v1/" + item.item_id).encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "big"))
    style = ("table", "table", "label", "prose")[rng.integers(4)]
    order = list(range(len(item.target.joints)))
    if rng.integers(4):
        rng.shuffle(order)
    return style, order


def reprint(text, style, order):
    first, rest = text.split("Motors, in robot B's order")
    table, homes, rest = rest.split("\n\n", 2)
    head, *values = homes.splitlines()
    if sorted(order) != list(range(len(values))) or len(table.splitlines()) != len(order) + 2:
        raise ValueError("incomplete calibration")
    homes = "\n".join([head, *(values[i] for i in order)])
    if style == "table":
        motors = "Motors, in robot B's order" + table
    else:
        lines = ["Motor specifications in robot B's port order. Keep this order for all motor arrays."]
        for line in table.splitlines()[2:]:
            port, motor, joint, factors, gear, counts = line.split(" | ")
            if style == "label":
                lines.append(
                    f"[{port}] {motor} | gear {gear} | encoder {counts} counts/rev | drives {joint} | {factors}"
                )
            elif style == "prose":
                lines.append(
                    f"Motor {port} ({motor}) has {counts} encoder counts per revolution and gear {gear}. "
                    f"It drives {joint} with {factors}."
                )
            else:
                raise ValueError("unknown motor format")
        motors = "\n".join(lines)
    return first + motors + "\n\n" + homes + "\n\n" + rest


def training_prompt(item):
    return reprint(render(item), *presentation(item))


def answer(item, order):
    """Keep the original coordinate change. Read the two lists separately, and size the map from the input layer."""
    code = logic_first("```python\n" + worked_example(item) + "\n```")
    robot = item.target
    rows = []
    for i in order:
        joint = robot.joints[i]
        rows.append(f"        {joint!r}: ({robot.home[i]:g}, {STANCE[joint]:g}),")
    before, table = code.split("    joints = [\n")
    _, after = table.split("    ]\n", 1)
    code = before + "    angles = {\n" + "\n".join(rows) + "\n    }\n" + after
    code = code.replace(
        "Shaft nameplate data in motor order, then zero and stance in joint order.",
        "Take joint order from the source controller. Look up each calibration by name.",
    )
    code = code.replace("weights, motors, joints,", "weights, names, motors, angles,")
    code = code.replace("    motors = [", f"    names = {list(item.source.joints)!r}\n    motors = [")
    code = code.replace("names, home, stance = zip(*joints)", "home, stance = zip(*(angles[j] for j in names))")
    # Choose the input layer before building its map. Its width may differ from the hidden-state width.
    before, block = code.split("    recurrent = ")
    layer, after = block.split("    bias = ", 1)
    code = before + "    bias = " + after
    code = code.replace("    T = np.zeros", "    recurrent = " + layer + "    T = np.zeros")
    return code.replace("11 + 3*n", "weights[first].shape[1]")


def build():
    data, provenance = [], []
    for item in source_items(extended=True):
        style, order = presentation(item)
        prompt = reprint(render(item), style, order)
        data.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer(item, order)},
                ],
                "reasoning_effort": "low",
            }
        )
        provenance.append(
            {
                "id": item.item_id,
                "recipe": item.recipe,
                "joints": len(order),
                "motor_format": style,
                "shuffled": order != sorted(order),
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            }
        )
    return data, provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(("train", "provenance"), build(), strict=True):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
