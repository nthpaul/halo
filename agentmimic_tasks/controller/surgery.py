"""Exact weight surgery: rewrite a controller's weights so it drives a robot whose conventions changed.

A robot's conventions are an `Interface` (joint order and signs, default pose, position/velocity/action scales).
Every change between two interfaces is affine in the joint-related observation blocks and in the action, so the
edit folds into the LSTM's input weights and bias and the actor's last layer, with no gradient steps:

    obs_src_block = M @ obs_tgt_block + c        ->  W_ih[:, block] @ M,  bias_ih += W_ih[:, block] @ c
    action_tgt    = A @ action_src + e           ->  W_out = A @ W_out,   b_out = A @ b_out + e
    last-action input is action_tgt              ->  W_ih[:, last] @ inv(A),  bias_ih -= W_ih[:, last] @ inv(A) @ e
"""

import numpy as np
from g1_interface import Interface
from g1_policy import ACT_DIM

OMEGA = slice(0, 3)
GRAVITY = slice(3, 6)
POS = slice(9, 21)
VEL = slice(21, 33)
LAST = slice(33, 45)
PHASE = slice(45, 47)


def random_interface(rng: np.random.Generator) -> Interface:
    """A G1 with every convention changed at random: joint order and signs, IMU mounting, gait clock, scales."""
    return Interface(
        joint_order=rng.permutation(ACT_DIM),
        joint_sign=rng.choice([-1.0, 1.0], ACT_DIM),
        imu=np.diag(rng.choice([-1.0, 1.0], 3))[rng.permutation(3)],
        phase_shift=float(rng.uniform(-np.pi, np.pi)),
        action_scale=rng.uniform(0.1, 0.6, ACT_DIM),
        pos_scale=rng.choice([1.0, np.degrees(1.0)], ACT_DIM),
        vel_scale=rng.uniform(0.01, 0.2, ACT_DIM),
    )


def joint_matrix(iface: Interface) -> np.ndarray:
    """Signed permutation taking physical G1 joint values to this robot's reported values: q_robot = J @ q_g1."""
    n = len(iface.joint_order)
    j = np.zeros((n, n))
    j[np.arange(n), iface.joint_order] = iface.joint_sign
    return j


def last_layer(weights: dict) -> str:
    layer = 0
    while f"actor.{layer + 2}.weight" in weights:
        layer += 2
    return f"actor.{layer}"


def reference_edit(weights: dict, src: Interface, tgt: Interface) -> dict:
    """Weights that act on a `tgt` robot exactly as `weights` act on a `src` robot."""
    r = joint_matrix(src) @ joint_matrix(tgt).T  # tgt-reported joint values -> src-reported
    m_pos = np.diag(src.pos_scale) @ r @ np.diag(1 / tgt.pos_scale)
    c_pos = src.pos_scale * (r @ tgt.default - src.default)
    m_vel = np.diag(src.vel_scale) @ r @ np.diag(1 / tgt.vel_scale)
    a = np.diag(1 / tgt.action_scale) @ r.T @ np.diag(src.action_scale)
    e = (r.T @ src.default - tgt.default) / tgt.action_scale
    a_inv = np.linalg.inv(a)
    m_imu = src.imu @ tgt.imu.T
    shift = src.phase_shift - tgt.phase_shift  # [sin, cos](x + shift) as a rotation of [sin, cos](x)
    m_phase = np.array([[np.cos(shift), np.sin(shift)], [-np.sin(shift), np.cos(shift)]])

    out = {k: v.copy() for k, v in weights.items()}
    w_ih = weights["lstm.weight_ih_l0"]
    out["lstm.weight_ih_l0"][:, OMEGA] = w_ih[:, OMEGA] @ m_imu
    out["lstm.weight_ih_l0"][:, GRAVITY] = w_ih[:, GRAVITY] @ m_imu
    out["lstm.weight_ih_l0"][:, PHASE] = w_ih[:, PHASE] @ m_phase
    out["lstm.weight_ih_l0"][:, POS] = w_ih[:, POS] @ m_pos
    out["lstm.weight_ih_l0"][:, VEL] = w_ih[:, VEL] @ m_vel
    out["lstm.weight_ih_l0"][:, LAST] = w_ih[:, LAST] @ a_inv
    out["lstm.bias_ih_l0"] = weights["lstm.bias_ih_l0"] + w_ih[:, POS] @ c_pos - w_ih[:, LAST] @ a_inv @ e
    head = last_layer(weights)
    out[f"{head}.weight"] = a @ weights[f"{head}.weight"]
    out[f"{head}.bias"] = a @ weights[f"{head}.bias"] + e
    return out
