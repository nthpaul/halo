"""Read the two published G1 datasheet formats and apply the analytical solution.

The reader knows the stock policy, both printing conventions and the conversion algebra.
It receives only the text and policy weights. It has no dataset index or access to the
target object. This is a task-specific engineering baseline, with no model inference.
"""

import argparse
import hashlib
import re
from pathlib import Path

from prompt_variants import question
from surgery_hw import HwItem, HwRobot, reference_edit
from surgery_task import LEGS, stock
from transfer import THRESHOLD, encode, problems


def numbers(text):
    return tuple(map(float, text.split(", ")))


def parse(text: str) -> HwItem:
    source = stock(LEGS["g1_legs"])
    joints = source.joints
    _, body = text.split("\nROBOT B: datasheet\n")
    n = len(joints)
    notes = "Robot B's motor ports." in body

    def value(pattern):
        match = re.search(pattern, body, re.MULTILINE)
        if not match:
            raise ValueError(f"missing field {pattern}")
        return match[1]

    if notes:
        rows = re.findall(
            r"^Port (\d+) \((\w+)\): (\d+) counts/rev, gear (\S+)\. Drives ([\w +]+), (.+)\.$", body, re.MULTILINE
        )
    else:
        table = value(r"encoder counts per motor revolution\n((?:\d+ \| [^\n]+\n)+)")
        rows = []
        for line in table.splitlines():
            port, motor, drives, coefficients, gear, counts = line.split(" | ")
            rows.append((port, motor, counts, gear, drives, coefficients))

    homes = dict(re.findall(r"^  (\w+): home ([^,]+), standing ", body, re.MULTILINE))
    if set(homes) != set(joints) or len(rows) != n:
        raise ValueError("incomplete motor or joint table")
    coupling = []
    for k, (port, _, _, _, drives, coefficients) in enumerate(rows):
        if int(port) != k:
            raise ValueError("unexpected motor order")
        if coefficients.startswith("axis "):
            factors = [float(coefficients.split()[1])]
        else:
            factors = numbers(coefficients.partition("[")[2].partition("]")[0])
        row = [0.0] * n
        for joint, scale in zip(drives.split(" + "), factors, strict=True):
            row[joints.index(joint)] = scale
        coupling.append(tuple(row))

    target = HwRobot(
        joints=joints,
        motors=tuple(r[1] for r in rows),
        coupling=tuple(coupling),
        gear=tuple(float(r[3]) for r in rows),
        counts_per_rev=tuple(int(r[2]) for r in rows),
        home=tuple(float(homes[j]) for j in joints),
        pos_gain=float(value(r"^- motor_pos .+ \* (\S+)$")),
        vel_gain=float(value(r"^- motor_vel .+ \* (\S+)$")),
        action_deg=numbers(value(r"deg = \[(.+)\]\.")),
        imu_quat=numbers(value(r"unit quaternion .+ = \(([^)]+)\)")),
        gyro_gain=float(value(r"^- gyro .+ times (\S+)$")),
        cmd_gain=numbers(value(r"^- command .+ \* \((.+)\)$")),
        phase_offset=float(value(r"^- clock .+ \+ ([^ )]+)\) mod 1$")),
        layout=tuple(re.findall(r"(\w+)\[", value(r"^layout: (.+)$"))),
    )
    if len(target.action_deg) != n:
        raise ValueError("wrong action size")
    # A full round trip checks the stock robot, layer shapes, block widths and unparsed constants.
    item = HwItem("from-text", "manual", "g1", 0, source, target)
    if question(item, "notes" if notes else "standard") != text:
        raise ValueError("manual outside the supported grammar")
    return item


def edit(text: str, weights: dict) -> dict:
    return reference_edit(weights, parse(text))


def evaluate(seed, variant):
    for it in problems(seed):
        text = question(it, variant)
        try:
            result = edit(text, it.weights())
            score, error = it.score(result, it.weights())
        except ValueError:
            score, error = 0.0, "invalid manual"
        yield {
            "item_seed": seed,
            "item_id": it.item_id,
            "variant": variant,
            "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "score": score,
            "passed": score > THRESHOLD,
            "error": error,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("xb") as f:
        for seed, variant in ((32103, "standard"), (32103, "notes"), (32104, "standard")):
            rows = list(evaluate(seed, variant))
            f.write(encode(rows))
            print(  # noqa: T201
                seed,
                variant,
                sum(row["passed"] for row in rows),
                "/",
                len(rows),
                "minimum",
                min(row["score"] for row in rows),
            )
