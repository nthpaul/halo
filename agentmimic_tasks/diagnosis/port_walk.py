"""Replay a G1 controller with a persistent sign change at a raw hardware port."""

import re
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "controller"))
from g1_sim import DECIMATION, SIM_DT, physical_state, rollout_controller  # noqa: E402
from walking import HW_EXTRA  # noqa: E402
from walking import surgery_hw as hw  # noqa: E402

PUSH_START = 20
PUSH_WIDTH = 5


def _signs(robot, fault, fix):
    motor = np.ones(len(robot.motors))
    sensor = np.ones(hw.obs_size(robot))
    velocity = robot.slices()["motor_vel"]
    for injection, label in ((True, fault), (False, fix)):
        if label == "healthy":
            continue
        match = re.fullmatch(r"(motor|sensor) (0|[1-9][0-9]*)", label)
        if not match:
            raise ValueError("expected healthy or a zero-based motor or sensor index")
        kind, text = match.groups()
        index = int(text)
        signs = motor if kind == "motor" else sensor
        if index >= len(signs):
            raise ValueError("port out of range")
        if injection and kind == "sensor" and not velocity.start <= index < velocity.stop:
            raise ValueError("sensor faults require an absolute motor_vel input index")
        signs[index] *= -1
    return motor, sensor


def record(scene, weights, robot, seed, fault, fix="healthy", push=0, frames=None, *, after=0):
    """Return the rollout, raw policy inputs and requested actions through the first fall or five seconds.

    The fault starts at tick one. Apply any fix after the specified number of observation/request
    pairs, from tick one by default. The signed push in N s/kg starts just after the 0.40 s
    observation. Count only intervals integrated before the recording stopped.
    """
    if type(after) is not int or after < 0:
        raise ValueError("expected a nonnegative number of whole control ticks")
    compensated = _signs(robot, fault, fix)
    motor, sensor = _signs(robot, fault, "healthy")
    if push not in (-0.4, 0, 0.4) or scene.opt.timestep != SIM_DT:
        raise ValueError("expected a signed push of 0 or ±0.4 N s/kg and a 2 ms physics step")
    observations, actions = [], []
    push_ticks = 0
    if push:
        pelvis = scene.body("pelvis").id
        force = push * mujoco.mj_getTotalmass(scene) / (PUSH_WIDTH * DECIMATION * SIM_DT)

    def read(data, last, t):
        nonlocal push_ticks, motor, sensor
        if len(observations) == after:
            motor, sensor = compensated
        sample = hw.observe_hw(robot, physical_state(data, t), last, HW_EXTRA) * sensor
        observations.append(sample.copy())
        if push:
            tick = len(observations)
            push_ticks += int(data.xfrc_applied[pelvis, 1] != 0)
            data.xfrc_applied[pelvis, 1] = force if PUSH_START <= tick < PUSH_START + PUSH_WIDTH else 0
        return sample

    def write(action):
        # Preserve the policy's own requested action in both the record and the next observation.
        actions.append(action.copy())
        return hw.targets_hw(robot, action * motor)

    run = rollout_controller(scene, weights, read, write, seconds=5.0, seed=seed, frames=frames)
    x, u = np.stack(observations), np.stack(actions)
    if not (np.isfinite(x).all() and np.isfinite(u).all() and np.isfinite(run["distance"])):
        raise FloatingPointError("nonfinite port recording")
    return {**run, "push_ticks": push_ticks}, x, u
