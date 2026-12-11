"""Render one weight-surgery item as the model's user message."""

import numpy as np
from surgery_task import GAIT_PERIOD, STANCE, TOLERANCE, Item, Robot, build_network, network_dims

TEMPLATE = """\
A walking controller was built for robot A. Rewrite its weights so that, running on robot B, it commands exactly the \
same physical joint targets as the original does on robot A. No training: compute the new weights directly.

CONTROLLER
weights is a dict of numpy float64 arrays:
{shapes}
{forward}

HOW A ROBOT TALKS TO THE CONTROLLER
Every 0.02 s the robot builds an observation vector by concatenating its blocks in its layout order, feeds it to the \
controller, and turns the controller's output (the action) into joint targets. With body-frame angular velocity w, \
body-frame unit gravity vector g, commanded velocity v = (vx, vy, yaw rate), time t and physical joint angles and \
velocities:
- ang_vel (3) = imu @ w * ang_vel_scale
- gravity (3) = imu @ g
- command (3) = v * cmd_scale (elementwise)
- joint_pos (n): for the robot's k-th joint, (sign_k * physical angle - default_k) * pos_scale_k
- joint_vel (n): sign_k * physical angular velocity * vel_scale_k
- last_action (n): the controller's own previous output (zeros on the first step)
- phase (2) = [sin(2*pi*t/{period} + phase_shift), cos(2*pi*t/{period} + phase_shift)]
- action -> target: the k-th joint's physical target angle = sign_k * (action_k * action_scale_k + default_k)
default_k = sign_k * (the joint's physical standing angle), so every robot stands in the same physical pose. Both \
robots start with zero controller state and zero last action.

ROBOT A (the controller's robot)
{robot_a}

ROBOT B (the new robot)
{robot_b}

Scoring: both robots are driven through the same random physical trajectories. For each physical joint, gap = the \
largest difference between the two physical target angles over all steps; the score is the mean over joints of \
exp(-gap / {tol}). An exact edit scores 1.

Reason as needed, then end your answer with one ```python code block that defines \
`edit(weights: dict) -> dict` (weights maps each name to a numpy float64 array), returning every key with its original shape. \
Import only math and numpy. edit must finish within 60 s on one CPU core, or the answer scores 0."""

LSTM_FORWARD = """\
Forward pass for observation x (one control step; h and c start at zero):
  gates = W_ih @ x + b_ih + W_hh @ h + b_hh, with W_ih = lstm.weight_ih_l0 and so on
  i, f, gg, o = the four equal row-blocks of gates, in that order
  c = sigmoid(f) * c + sigmoid(i) * tanh(gg);  h = sigmoid(o) * tanh(c)
  then, starting from y = h:
{actor}"""
MLP_FORWARD = """\
Forward pass for observation x, starting from y = x:
{actor}"""


def _actor(weights: dict, prefix: str) -> str:
    layers = sorted({int(k.split(".")[1]) for k in weights if k.startswith(prefix + ".")})
    lines = [f"  y = ELU({prefix}.{i}.weight @ y + {prefix}.{i}.bias)" for i in layers[:-1]]
    lines.append(f"  action = {prefix}.{layers[-1]}.weight @ y + {prefix}.{layers[-1]}.bias")
    return "\n".join(lines) + "\n  ELU(z) = z if z > 0 else exp(z) - 1"


def robot_table(robot: Robot) -> str:
    lines = ["layout: " + ", ".join(f"{b}[{s.start}:{s.stop}]" for b, s in robot.slices().items())]
    lines.append("k | joint | sign | standing angle | default | pos_scale | vel_scale | action_scale")
    default = robot.default()
    for k, joint in enumerate(robot.joints):
        lines.append(
            f"{k} | {joint} | {robot.signs[k]:+g} | {STANCE[joint]:g} | {default[k]:g} | {robot.pos_scale[k]:.10g} | "
            f"{robot.vel_scale[k]:.10g} | {robot.action_scale[k]:.10g}"
        )
    imu = np.array(robot.imu)
    lines.append("imu rows = [" + "; ".join(" ".join(f"{v:g}" for v in row) for row in imu) + "]")
    lines.append(
        f"ang_vel_scale = {robot.ang_vel_scale:.10g}, cmd_scale = {' '.join(f'{v:.10g}' for v in robot.cmd_scale)}"
    )
    lines.append(f"phase_shift = {robot.phase_shift:.10g}")
    return "\n".join(lines)


def controller_text(weights: dict) -> tuple[str, str]:
    """(shape list, forward-pass text) for a controller's weights."""
    shapes = "\n".join(f"  {k}: {tuple(v.shape)}" for k, v in weights.items())
    if "lstm.weight_ih_l0" in weights:
        return shapes, LSTM_FORWARD.format(actor=_actor(weights, "actor"))
    return shapes, MLP_FORWARD.format(actor=_actor(weights, "mlp"))


def render(item: Item) -> str:
    shapes, forward = controller_text(build_network(item.network, item.network_seed, *network_dims(item)))
    return TEMPLATE.format(
        shapes=shapes,
        forward=forward,
        period=GAIT_PERIOD,
        robot_a=robot_table(item.source),
        robot_b=robot_table(item.target),
        tol=TOLERANCE,
    )
