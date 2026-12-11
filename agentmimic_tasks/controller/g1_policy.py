"""Unitree's G1 walking policy (unitree_rl_gym, deploy/pre_train/g1/motion.pt) as plain numpy weights.

The exported policy is an LSTM (47 -> 64) followed by an MLP actor (64 -> 32 -> 12, ELU). `forward` runs it with
explicit LSTM state so an edited copy of the weights runs the same way. Observation layout, from
deploy_mujoco.py: [ang_vel*0.25 (3), gravity (3), cmd*[2,2,0.25] (3), q - default (12), dq*0.05 (12),
last action (12), sin/cos gait phase (2)]; target joint angle = action*0.25 + default.
"""

import numpy as np

OBS_DIM = 47
ACT_DIM = 12
JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def initial_state(weights: dict[str, np.ndarray], batch: int = 1) -> tuple[np.ndarray, np.ndarray]:
    hidden = weights["lstm.weight_hh_l0"].shape[1]
    return np.zeros((batch, hidden)), np.zeros((batch, hidden))


def forward(
    weights: dict[str, np.ndarray], obs: np.ndarray, state: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """One control step: obs (B, 47) -> action (B, 12), new (h, c). PyTorch LSTM gate order i, f, g, o."""
    h, c = state
    gates = obs @ weights["lstm.weight_ih_l0"].T + weights["lstm.bias_ih_l0"]
    gates = gates + h @ weights["lstm.weight_hh_l0"].T + weights["lstm.bias_hh_l0"]
    i, f, g, o = np.split(gates, 4, axis=-1)
    c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
    h = _sigmoid(o) * np.tanh(c)
    x = h
    layer = 0
    while f"actor.{layer}.weight" in weights:
        x = x @ weights[f"actor.{layer}.weight"].T + weights[f"actor.{layer}.bias"]
        if f"actor.{layer + 2}.weight" in weights:
            x = _elu(x)
        layer += 2
    return x, (h, c)
