"""Stock G1 rollout with 2 ms joint-speed readings around each requested target change."""

import mujoco
import numpy as np
from diagnose import NAMES
from g1_interface import ACTION_SCALE, DEFAULT, Interface, observe, targets
from g1_policy import forward, initial_state
from g1_sim import DECIMATION, FALL_HEIGHT, KDS, KPS, SIM_DT
from response_eval import JITTER_RAD


def simulate(
    scene,
    weights,
    seed,
    *,
    motor=None,
    onset=251,
    bump_step=0,
    force=0.0,
    jitter=False,
    call=None,
    sensor_fix=False,
    spacing=1,
):
    """Use one-based command ticks for onset and call=(apply_tick, index), physics steps for bump_step.

    Edge t-1 has speeds spacing steps before, at and spacing steps after command t, then its requested offsets.
    No edge is returned for the terminal observation. Supply a correction only after collecting its evidence.
    """
    n = len(NAMES)
    if scene.opt.timestep != SIM_DT or SIM_DT != 0.002 or DECIMATION != 10:
        raise ValueError("expected 500 Hz physics and 50 Hz control")
    if type(spacing) is not int or not 0 < spacing < DECIMATION:
        raise ValueError("spacing must be an integer number of physics steps within one control period")
    if (motor is not None and motor not in range(n)) or onset < 1:
        raise ValueError("invalid motor index or onset")
    if call is not None and (call[0] < 1 or call[1] not in range(n)):
        raise ValueError("invalid correction tick or motor index")
    if bump_step < 0 or (force and not bump_step) or not np.isfinite(force):
        raise ValueError("expected a one-based bump step and finite force")
    if jitter and (motor is not None or force or call is not None):
        raise ValueError("jitter is for healthy calibration only")

    data = mujoco.MjData(scene)
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(300_000 + seed) if jitter else None
    data.qpos[7:] = DEFAULT + rng.normal(0, 0.02, n)
    data.qvel[:] = rng.normal(0, 0.05, scene.nv)
    mujoco.mj_forward(scene, data)
    start = float(data.qpos[0])
    pelvis = scene.body("pelvis").id
    iface = Interface()
    memory = initial_state(weights)
    last = np.zeros(n)
    target = DEFAULT.copy()
    samples, states = [], []
    fall = applied = None
    loaded = 0
    steps = 250 * DECIMATION
    speeds = np.empty((steps + 1, n))
    for step in range(1, steps + 1):
        active = bool(force) and bump_step <= step < bump_step + 50
        data.xfrc_applied[pelvis, 1] = force if active else 0.0
        loaded += int(active)
        data.ctrl[:] = (target - data.qpos[7:]) * KPS - data.qvel[6:] * KDS
        mujoco.mj_step(scene, data)
        speeds[step] = data.qvel[6:]
        if step % DECIMATION:
            continue
        if data.warning.number[mujoco.mjtWarning.mjWARN_BADQPOS :].any():
            raise FloatingPointError("invalid physical state")
        tick = step // DECIMATION
        states.append(np.concatenate((data.qpos, data.qvel, last)))
        q, v = data.qpos[7:], speeds[step]
        if call and tick >= call[0] and sensor_fix and data.qpos[2] >= FALL_HEIGHT:
            v = v.copy()
            v[call[1]] *= -1
        obs = observe(iface, q, v, data.qpos[3:7], data.qvel[3:6], last, step * SIM_DT)
        out, memory = forward(weights, obs[None], memory)
        last = out[0]
        request = last.copy()
        if noise is not None:
            request += JITTER_RAD * noise.normal(size=n) / ACTION_SCALE
        samples.append(np.stack((q - DEFAULT, v, request * ACTION_SCALE)))
        if data.qpos[2] < FALL_HEIGHT:
            fall = tick
            break
        if motor is not None and tick >= onset:
            request[motor] *= -1
        if call is not None and tick >= call[0]:
            if not sensor_fix:
                request[call[1]] *= -1
            applied = call[0]
        target = targets(iface, request)
        if not np.all(np.abs(target) * KPS < mujoco.mjMAXVAL):
            raise FloatingPointError("invalid joint targets")
    frames = np.asarray(samples)
    center = np.arange(DECIMATION, len(frames) * DECIMATION, DECIMATION)
    edges = np.stack((speeds[center - spacing], speeds[center], speeds[center + spacing], frames[:-1, 2]), axis=1)
    run = {
        "distance": float(data.qpos[0] - start),
        "fall": fall,
        "applied": applied,
        "force_steps": loaded,
    }
    return run, np.asarray(states), frames, edges
