"""Check Unitree's G1 walking policy on Modal CPU: export it to numpy, prove the numpy copy matches, and walk it.

Reads motion.pt and the G1 MJCF from a local unitree_rl_gym checkout (BSD-3). Writes the exported weights next to
this file (g1_policy_weights.npz) and logs the layer shapes, the torch-vs-numpy gap and the rollouts.

    modal run agentmimic_tasks/controller/modal_g1.py::probe_main --unitree <path to unitree_rl_gym>
"""

import io
import json
import logging
import os
import sys
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HERE = Path(__file__).parent
UNITREE = Path(os.environ.get("UNITREE_RL_GYM", "/tmp/unitree_rl_gym"))

app = modal.App("g1-controller")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libosmesa6", "libgl1")
    .pip_install("mujoco==3.3.*", "numpy==2.2.*", "imageio[ffmpeg]==2.37.*")
    .pip_install("torch==2.7.*", index_url="https://download.pytorch.org/whl/cpu")
    .env({"MUJOCO_GL": "osmesa"})
    .add_local_dir(UNITREE / "resources/robots/g1_description", "/opt/g1_description")
    .add_local_file(UNITREE / "deploy/pre_train/g1/motion.pt", "/opt/motion.pt")
    .add_local_dir(HERE, "/opt/controller", ignore=["__pycache__", "test_*.py"])
)

with image.imports():
    import mujoco
    import numpy as np
    import torch

    sys.path.insert(0, "/opt/controller")
    from g1_interface import Interface
    from g1_policy import OBS_DIM, forward, initial_state
    from g1_sim import rollout
    from surgery import random_interface, reference_edit


def _export(policy) -> dict:
    weights = {}
    for name, tensor in list(policy.named_parameters()) + list(policy.named_buffers()):
        logger.info("  %-28s %s", name, tuple(tensor.shape))
        if name.startswith(("memory.", "actor.")):
            weights[name.replace("memory.", "lstm.")] = tensor.detach().double().numpy()
    return weights


def _torch_gap(policy, weights: dict) -> float:
    """Max |torch - numpy| action over 4 sequences of 50 steps from zero LSTM state."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(4):
        for buffer in policy.buffers():
            buffer.zero_()
        state = initial_state(weights)
        for _ in range(50):
            obs = rng.normal(0, 1, (1, OBS_DIM))
            ours, state = forward(weights, obs, state)
            theirs = policy(torch.from_numpy(obs).float()).detach().double().numpy()
            worst = max(worst, float(np.abs(ours - theirs).max()))
    return worst


@app.function(image=image, cpu=4, timeout=1800)
def probe(seeds: int = 4) -> dict:
    policy = torch.jit.load("/opt/motion.pt")
    logger.info("policy code:\n%s", policy.code)
    weights = _export(policy)
    gap = _torch_gap(policy, weights)
    logger.info("torch vs numpy max action gap: %.2e", gap)
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = 0.002
    walks = [rollout(model, weights, Interface(), seconds=10.0, seed=s) for s in range(seeds)]
    for w in walks:
        logger.info("walk: %s", w)
    buf = io.BytesIO()
    np.savez(buf, **weights)
    return {"gap": gap, "walks": walks, "npz": buf.getvalue()}


@app.function(image=image, cpu=2, timeout=1800)
def walk_changed(robot_seed: int, seeds: int = 3) -> dict:
    """One randomly changed G1: walk it with the unedited policy and with the reference edit."""
    weights = dict(np.load("/opt/controller/g1_policy_weights.npz"))
    model = mujoco.MjModel.from_xml_path("/opt/g1_description/scene.xml")
    model.opt.timestep = 0.002
    robot = random_interface(np.random.default_rng(robot_seed))
    edited = reference_edit(weights, Interface(), robot)
    return {
        "robot_seed": robot_seed,
        "unedited": [rollout(model, weights, robot, seed=s) for s in range(seeds)],
        "edited": [rollout(model, edited, robot, seed=s) for s in range(seeds)],
    }


@app.local_entrypoint()
def surgery_main(robots: int = 8):
    for r in walk_changed.map(range(robots)):
        unedited = ", ".join(
            f"{w['distance']:.2f} m" + (f" fell {w['fell_at']:.1f}s" if w["fell_at"] else "") for w in r["unedited"]
        )
        edited = ", ".join(
            f"{w['distance']:.2f} m" + (f" fell {w['fell_at']:.1f}s" if w["fell_at"] else "") for w in r["edited"]
        )
        logger.info("robot %d | unedited: %s | edited: %s", r["robot_seed"], unedited, edited)


@app.local_entrypoint()
def probe_main(seeds: int = 4):
    result = probe.remote(seeds)
    (HERE / "g1_policy_weights.npz").write_bytes(result.pop("npz"))
    logger.info(json.dumps(result, indent=1))
