"""Move the fixed algorithm above the variable part of each answer. Leave the prompts untouched."""

import argparse
import json
from pathlib import Path

from teach_edits import build

ARGS = "weights, motors, joints, layout, gyro_gain, cmd_gain, pos_gain, vel_gain, phase, quat, deg"


def logic_first(answer: str) -> str:
    prefix, tables = answer.split("def edit(weights):\n")
    fields, method = tables.split("    names, home, stance = zip(*joints)\n")
    algorithm = "    names, home, stance = zip(*joints)\n" + method.removesuffix("\n```")
    return (
        f"{prefix}def convert({ARGS}):\n"
        f"{algorithm}\n\n"
        f"def edit(weights):\n{fields.rstrip()}\n"
        f"    return convert({ARGS})\n```"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, source = build(extended=True)
    for row in rows:
        assistant = row["messages"][1]
        assistant["content"] = logic_first(assistant["content"])
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("train", rows), ("provenance", source)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))


if __name__ == "__main__":
    main()
