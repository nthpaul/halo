"""Run the G1 walking policy (numpy weights) in MuJoCo, headless, the way unitree_rl_gym's deploy_mujoco.py does.

50 Hz policy over a 500 Hz simulation, PD torques to the 12 leg motors, walking command 0.5 m/s forward. A rollout
reports how far the pelvis travelled and whether (and when) it fell. `interface` sits between robot and policy: it
turns the robot's raw readings into the policy's observation and its action into joint targets, so a robot whose
conventions differ is modelled by a different interface, with the physics unchanged.
"""

import mujoco
import numpy as np
from g1_interface import DEFAULT, Interface, observe, targets
from g1_policy import ACT_DIM, forward, initial_state

SIM_DT = 0.002
DECIMATION = 10
KPS = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], dtype=float)
KDS = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], dtype=float)
FALL_HEIGHT = 0.5


def rollout(
    model: mujoco.MjModel,
    weights: dict,
    iface: Interface,
    seconds: float = 10.0,
    seed: int = 0,
    frames: list | None = None,
    after_fall: float = 0.0,
) -> dict:
    """Walk for `seconds`; returns distance (m, forward) and fell_at (s or None).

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
        obs = observe(iface, data.qpos[7:], data.qvel[6:], data.qpos[3:7], data.qvel[3:6], action, t)
        out, state = forward(weights, obs[None], state)
        action = out[0]
        target = targets(iface, action)
        if frames is not None:
            frames.append(data.qpos.copy())
        if fell_at is None and data.qpos[2] < FALL_HEIGHT:
            fell_at = t
        if fell_at is not None and t >= fell_at + after_fall:
            break
    return {"distance": float(data.qpos[0] - start[0]), "fell_at": fell_at, "seconds": seconds}
