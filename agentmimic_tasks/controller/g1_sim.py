"""Run the G1 walking policy (numpy weights) in MuJoCo, headless, the way unitree_rl_gym's deploy_mujoco.py does.

50 Hz policy over a 500 Hz simulation, PD torques to the 12 leg motors, walking command 0.5 m/s forward. A rollout
reports how far the pelvis travelled and whether (and when) it fell. The controller's observe/targets pair sits
between robot and policy: it turns the robot's raw readings into the policy's observation and its action into joint
targets, so a robot whose conventions differ is modelled by a different pair, with the physics unchanged.
"""

from collections.abc import Callable

import mujoco
import numpy as np
from g1_interface import CMD, DEFAULT, Interface, gravity_orientation, observe, targets
from g1_policy import ACT_DIM, forward, initial_state

SIM_DT = 0.002
DECIMATION = 10
KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], dtype=float)
KDS = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], dtype=float)
FALL_HEIGHT = 0.5

Observe = Callable[[mujoco.MjData, np.ndarray, float], np.ndarray]  # (data, last action, t) -> observation
Targets = Callable[[np.ndarray], np.ndarray]  # action -> physical joint targets, sim joint order


def physical_state(data: mujoco.MjData, t: float) -> dict:
    """The physical state {omega, gravity, cmd, q, dq, t} with the stock walking command, in sim joint order."""
    return {
        "omega": data.qvel[3:6].copy(),
        "gravity": gravity_orientation(data.qpos[3:7]),
        "cmd": CMD,
        "q": data.qpos[7:].copy(),
        "dq": data.qvel[6:].copy(),
        "t": t,
    }


def rollout_controller(
    model: mujoco.MjModel,
    weights: dict,
    observe_fn: Observe,
    targets_fn: Targets,
    seconds: float = 10.0,
    seed: int = 0,
    frames: list | None = None,
    after_fall: float = 0.0,
) -> dict:
    """Walk for `seconds` under any observe/targets pair; returns distance (m, forward) and fell_at (s or None).

    Stops `after_fall` seconds after a fall (default: at the fall), so recorded `frames` can show the robot land.
    """
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    data.qpos[7:] = DEFAULT + rng.normal(0, 0.02, ACT_DIM)
    data.qvel[:] = rng.normal(0, 0.05, model.nv)
    mujoco.mj_forward(model, data)
    start = data.qpos[:3].copy()
    state = initial_state(weights)
    action = np.zeros(ACT_DIM)
    target = DEFAULT.copy()
    fell_at = None
    steps = int(seconds / SIM_DT)
    for k in range(steps):
        data.ctrl[:] = (target - data.qpos[7:]) * KPS - data.qvel[6:] * KDS
        mujoco.mj_step(model, data)
        if (k + 1) % DECIMATION:
            continue
        t = (k + 1) * SIM_DT
        # MuJoCo can reset an invalid state and continue. Such a restart cannot count as a walk.
        if data.warning.number[mujoco.mjtWarning.mjWARN_BADQPOS :].any():
            raise FloatingPointError(f"unstable MuJoCo state at {t:.2f} s")
        out, state = forward(weights, observe_fn(data, action, t)[None], state)
        action = out[0]
        target = targets_fn(action)
        if not np.all(np.abs(target) * KPS < mujoco.mjMAXVAL):
            raise FloatingPointError(f"invalid controller target at {t:.2f} s")
        if frames is not None:
            frames.append(data.qpos.copy())
        if fell_at is None and data.qpos[2] < FALL_HEIGHT:
            fell_at = t
        if fell_at is not None and t >= fell_at + after_fall:
            break
    return {"distance": float(data.qpos[0] - start[0]), "fell_at": fell_at, "seconds": seconds}


def rollout(
    model: mujoco.MjModel,
    weights: dict,
    iface: Interface,
    seconds: float = 10.0,
    seed: int = 0,
    frames: list | None = None,
    after_fall: float = 0.0,
) -> dict:
    """`rollout_controller` with the observation and targets of a robot described by an `Interface`."""

    def observe_iface(data: mujoco.MjData, action: np.ndarray, t: float) -> np.ndarray:
        return observe(iface, data.qpos[7:], data.qvel[6:], data.qpos[3:7], data.qvel[3:6], action, t)

    return rollout_controller(
        model, weights, observe_iface, lambda action: targets(iface, action), seconds, seed, frames, after_fall
    )
