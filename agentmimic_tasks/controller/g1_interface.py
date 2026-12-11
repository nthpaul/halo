"""A robot's conventions as the G1 policy sees them, and the observation and action mapping they imply.

`Interface()` is the stock G1 of unitree_rl_gym's deploy_mujoco.py. A robot whose conventions differ (joint order or
signs, how its IMU is mounted, its gait clock, position/velocity/action scales) is a different Interface over the
same physical robot. The default pose is the same physical stance in every interface, so a calibration offset on a
joint cancels out of the policy's inputs and outputs and needs no edit.
"""

from dataclasses import dataclass, field

import numpy as np
from g1_policy import ACT_DIM, OBS_DIM

DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0])
ACTION_SCALE = 0.25
CMD = np.array([0.5, 0.0, 0.0])
CMD_SCALE = np.array([2.0, 2.0, 0.25])
GAIT_PERIOD = 0.8


def gravity_orientation(quat: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quat
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


@dataclass
class Interface:
    """The robot's conventions as the policy sees them. The identity interface is the stock G1."""

    joint_order: np.ndarray = field(default_factory=lambda: np.arange(ACT_DIM))  # robot joint k = G1 joint order[k]
    joint_sign: np.ndarray = field(default_factory=lambda: np.ones(ACT_DIM))
    imu: np.ndarray = field(default_factory=lambda: np.eye(3))  # reported angular velocity and gravity = imu @ true
    phase_shift: float = 0.0  # radians added to the gait clock's angle
    action_scale: np.ndarray = field(default_factory=lambda: np.full(ACT_DIM, ACTION_SCALE))
    pos_scale: np.ndarray = field(default_factory=lambda: np.ones(ACT_DIM))  # obs = (q - default) * pos_scale
    vel_scale: np.ndarray = field(default_factory=lambda: np.full(ACT_DIM, 0.05))

    @property
    def default(self) -> np.ndarray:
        """The stock G1 default stance in this robot's joint order and signs."""
        return self.joint_sign * DEFAULT[self.joint_order]


def observe(iface: Interface, q_g1: np.ndarray, dq_g1: np.ndarray, quat, omega, last_action, t: float) -> np.ndarray:
    """Observation the policy receives on a robot with these conventions; q_g1/dq_g1 are physical G1 joint states."""
    q = iface.joint_sign * q_g1[iface.joint_order]
    dq = iface.joint_sign * dq_g1[iface.joint_order]
    angle = 2 * np.pi * (t % GAIT_PERIOD) / GAIT_PERIOD + iface.phase_shift
    obs = np.empty(OBS_DIM)
    obs[0:3] = iface.imu @ omega * 0.25
    obs[3:6] = iface.imu @ gravity_orientation(quat)
    obs[6:9] = CMD * CMD_SCALE
    obs[9:21] = (q - iface.default) * iface.pos_scale
    obs[21:33] = dq * iface.vel_scale
    obs[33:45] = last_action
    obs[45:47] = np.sin(angle), np.cos(angle)
    return obs


def targets(iface: Interface, action: np.ndarray) -> np.ndarray:
    """Physical G1 joint targets from a policy action interpreted in this robot's conventions."""
    robot_target = action * iface.action_scale + iface.default
    g1 = np.empty(ACT_DIM)
    g1[iface.joint_order] = iface.joint_sign * robot_target
    return g1
