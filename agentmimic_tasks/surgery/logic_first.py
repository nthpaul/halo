"""Move the fixed algorithm above the variable part of each answer. Leave the prompts untouched."""

import argparse
import json
from pathlib import Path

from teach_edits import build

ARGS = "weights, motors, joints, layout, gyro_gain, cmd_gain, pos_gain, vel_gain, phase, quat, deg"


def logic_first(answer: str, *, prompt: str | None = None) -> str:
    """Optionally resolve the input and output families from the training manual."""
    prefix, tables = answer.split("def edit(weights):\n")
    fields, method = tables.split("    names, home, stance = zip(*joints)\n")
    algorithm = "    names, home, stance = zip(*joints)\n" + method.removesuffix("\n```")
    if prompt is not None:
        layers = {"lstm.weight_ih_l0": "actor", "mlp.0.weight": "mlp"}
        matches = [name for name in layers if name in prompt]
        if len(matches) != 1:
            raise ValueError("expected one input layer in the manual")
        first = matches[0]
        before, conditional = algorithm.split("    recurrent = ")
        _, rest = conditional.split("    last = ")
        algorithm = (
            f"{before}    first = {first!r}\n"
            "    bias = first.replace('weight', 'bias')\n"
            f"    prefix = {layers[first]!r}\n"
            f"    last = {rest}"
        )
    return (
        f"{prefix}def convert({ARGS}):\n"
        f"{algorithm}\n\n"
        f"def edit(weights):\n{fields.rstrip()}\n"
        f"    return convert({ARGS})\n```"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--specialize", action="store_true", help="name only the layers used by each training policy")
    args = parser.parse_args()
    rows, source = build(extended=True)
    for row in rows:
        user, assistant = row["messages"]
        assistant["content"] = logic_first(assistant["content"], prompt=user["content"] if args.specialize else None)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("train", rows), ("provenance", source)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))


if __name__ == "__main__":
    main()
