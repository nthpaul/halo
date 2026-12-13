"""Generate a consistent worked solution for each small, synthetic controller.

The program puts the readings from the datasheet in tables and delegates the arithmetic to NumPy.
It assumes the source conventions in surgery_task.stock, which are fixed throughout this task.
The teacher is used to make training data only. Each completion must supply its own complete program.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

from surgery_hw import HwItem, generate
from surgery_hw_prompt import render
from surgery_task import STANCE, stock

logger = logging.getLogger(__name__)

PROGRAM = """import numpy as np

def edit(weights):
    # Shaft nameplate data in motor order, then zero and stance in joint order.
    motors = [
{motors}
    ]
    joints = [
{joints}
    ]
    layout = {layout}
    gyro_gain = {gyro_gain}
    cmd_gain = {cmd_gain}
    pos_gain, vel_gain = {pos_gain}, {vel_gain}
    phase = 2*np.pi*{phase}
    quat = {quat}
    deg = {degrees}

    names, home, stance = zip(*joints)
    n = len(names)
    M = np.zeros((n, n))
    counts = np.zeros(n)
    for i, (axes, gear, encoder) in enumerate(motors):
        for name, scale in axes.items():
            M[i, names.index(name)] = gear * scale
        counts[i] = encoder
    inv = np.linalg.inv(M)
    # The last output of the new policy is expressed in the same coordinates as this step.
    A = 0.25 * M / np.radians(deg)[:, None]
    w, x, y, z = quat / np.linalg.norm(quat)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    R = np.eye(3) + 2*w*K + 2*K@K
    s, c = np.sin(phase), np.cos(phase)

    # Read B's observation into A's coordinates. Unused channels keep zero weights.
    sizes = dict(gyro=3, accel=3, command=3, motor_pos=n, motor_vel=n,
                 last_action=n, clock=2, foot_contact=2, battery=1)
    block = dict()
    width = 0
    for name in layout:
        block[name] = slice(width, width + sizes[name])
        width += sizes[name]
    T = np.zeros((11 + 3*n, width))
    b = np.zeros(11 + 3*n)
    T[:3, block['gyro']] = R * np.radians(0.25) / gyro_gain
    T[3:6, block['accel']] = -R
    T[6:9, block['command']] = np.diag([2/3.6, 2/3.6, np.radians(0.25)] / np.array(cmd_gain))
    T[9:9+n, block['motor_pos']] = inv * (2*np.pi / (counts * pos_gain))
    b[9:9+n] = np.subtract(home, stance)
    T[9+n:9+2*n, block['motor_vel']] = inv * (0.05 * 2*np.pi / (60 * vel_gain))
    T[9+2*n:9+3*n, block['last_action']] = np.linalg.inv(A)
    T[-2:, block['clock']] = [[-s, c], [c, s]]

    # Fold the input and output maps into the original policy.
    recurrent = 'lstm.weight_ih_l0' in weights
    first = 'lstm.weight_ih_l0' if recurrent else 'mlp.0.weight'
    bias = first.replace('weight', 'bias')
    prefix = 'actor' if recurrent else 'mlp'
    last = max(int(k.split('.')[1]) for k in weights if k.startswith(prefix + '.'))
    head = prefix + '.' + str(last)
    out = dict(weights)
    out[first] = weights[first] @ T
    out[bias] = weights[bias] + weights[first] @ b
    out[head + '.weight'] = A @ weights[head + '.weight']
    out[head + '.bias'] = A @ weights[head + '.bias']
    return out"""


def worked_example(item: HwItem) -> str:
    robot = item.target
    if item.source != stock(list(robot.joints)):
        raise ValueError("this example requires the standard source interface")
    motors = []
    for i, row in enumerate(robot.coupling):
        axes = {name: v for name, v in zip(robot.joints, row, strict=True) if v}
        terms = ", ".join(f"{name!r}: {v:g}" for name, v in axes.items())
        motors.append(f"        ({{{terms}}}, {robot.gear[i]:g}, {robot.counts_per_rev[i]}),")
    joints = [
        f"        ({name!r}, {home:g}, {STANCE[name]:g})," for name, home in zip(robot.joints, robot.home, strict=True)
    ]
    return PROGRAM.format(
        motors="\n".join(motors),
        joints="\n".join(joints),
        layout=list(robot.layout),
        gyro_gain=f"{robot.gyro_gain:g}",
        cmd_gain=list(robot.cmd_gain),
        pos_gain=f"{robot.pos_gain:g}",
        vel_gain=f"{robot.vel_gain:g}",
        phase=f"{robot.phase_offset:g}",
        quat=[float(f"{x:.6g}") for x in robot.imu_quat],
        degrees=list(robot.action_deg),
    )


def build() -> tuple[list[dict], list[dict]]:
    train, provenance = [], []
    for seed in range(1, 5):
        for item in generate(seed, 100):
            if item.network == "g1" or len(item.source.joints) not in (6, 10):
                continue
            prompt = render(item)
            train.append(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": f"```python\n{worked_example(item)}\n```"},
                    ],
                    "reasoning_effort": "low",
                }
            )
            provenance.append(
                {
                    "id": item.item_id,
                    "joints": len(item.source.joints),
                    "recipe": item.recipe,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }
            )
    if not train or len({r["prompt_sha256"] for r in provenance}) != len(train):
        raise ValueError("empty dataset or duplicate prompts")
    return train, provenance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows, source = build()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in (("train", rows), ("provenance", source)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    logger.info("%d examples: %s", len(rows), Counter((r["joints"], r["recipe"]) for r in source))
