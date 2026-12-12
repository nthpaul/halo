"""Hardware-datasheet weight surgery: robot B is described the way its hardware reports, not as a conventions table.

B reads motors, not joints: encoder counts through a gearbox from a home offset, ankle motors that drive pitch and roll
together through a linkage, motor speed in rpm, a gyro in deg/s and an accelerometer in an IMU frame given as a
quaternion, a clock fed as [cos, sin] with a phase offset, and a sensor block A's controller never saw. Every map is
still affine in the physical state and the action, so an exact edit exists; scoring is the same physical-target check.
"""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from surgery_task import (
    GAIT_PERIOD,
    LEGS,
    STANCE,
    TOLERANCE,
    Robot,
    build_network,
    forward,
    input_key,
    output_prefix,
    stock,
    trajectories,
)

EXTRA_BLOCKS = {"foot_contact": 2, "battery": 1}
HW_BLOCKS = ("gyro", "accel", "command", "motor_pos", "motor_vel", "last_action", "clock")
ROTATIONS_90 = [
    m
    for m in (
        np.diag(s) @ np.eye(3)[list(p)]
        for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
        for s in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1))
    )
    if np.linalg.det(m) > 0
]


@dataclass(frozen=True)
class HwRobot:
    """Robot B. Motors are in B's order; coupling rows run over the physical joints in `joints` order."""

    joints: tuple[str, ...]
    motors: tuple[str, ...]
    coupling: tuple[tuple[float, ...], ...]  # motor angle_k = gear_k * sum_j coupling[k][j] * (q_j - home_j)
    gear: tuple[float, ...]
    counts_per_rev: tuple[int, ...]
    home: tuple[float, ...]  # per physical joint: the angle at which its encoder(s) read 0
    pos_gain: float  # motor_pos = encoder counts * pos_gain
    vel_gain: float  # motor_vel = motor speed in rpm * vel_gain
    action_deg: tuple[float, ...]  # motor k's target = its standing-pose angle + action_k * action_deg_k degrees
    imu_quat: tuple[float, float, float, float]  # IMU frame orientation in the body frame (w, x, y, z)
    gyro_gain: float  # gyro = angular velocity in deg/s, IMU frame, times gyro_gain
    cmd_gain: tuple[float, float, float]  # command = (vx km/h, vy km/h, yaw deg/s) * cmd_gain
    phase_offset: float  # clock = [cos 2 pi phi, sin 2 pi phi], phi = frac(t / period + phase_offset)
    layout: tuple[str, ...]

    def imu_matrix(self) -> np.ndarray:
        """R with columns = IMU axes in the body frame; a body vector v reads R.T @ v."""
        w, x, y, z = np.array(self.imu_quat) / np.linalg.norm(self.imu_quat)
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )

    def motor_matrix(self) -> np.ndarray:
        """Motor shaft angles (rad) = motor_matrix @ (q - home)."""
        return np.diag(self.gear) @ np.array(self.coupling)

    def block_sizes(self) -> dict[str, int]:
        n = len(self.motors)
        sizes = {"gyro": 3, "accel": 3, "command": 3, "motor_pos": n, "motor_vel": n, "last_action": n, "clock": 2}
        return {**sizes, **EXTRA_BLOCKS}

    def slices(self) -> dict[str, slice]:
        sizes, out, start = self.block_sizes(), {}, 0
        for block in self.layout:
            out[block] = slice(start, start + sizes[block])
            start += sizes[block]
        return out

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @staticmethod
    def from_dict(d: dict) -> "HwRobot":
        return HwRobot(
            **{
                k: tuple(map(tuple, v)) if k == "coupling" else (tuple(v) if isinstance(v, list) else v)
                for k, v in d.items()
            }
        )


def obs_size(robot: HwRobot) -> int:
    return sum(robot.block_sizes()[b] for b in robot.layout)


@dataclass(frozen=True)
class HwItem:
    item_id: str
    recipe: str
    network: str
    network_seed: int
    source: Robot
    target: HwRobot

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            ["hw", self.network, self.network_seed, self.source.to_dict(), self.target.to_dict()], sort_keys=True
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "recipe": self.recipe,
            "network": self.network,
            "network_seed": self.network_seed,
            "content_hash": self.content_hash,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
        }

    @staticmethod
    def from_dict(d: dict) -> "HwItem":
        return HwItem(
            d["item_id"],
            d["recipe"],
            d["network"],
            d["network_seed"],
            Robot.from_dict(d["source"]),
            HwRobot.from_dict(d["target"]),
        )

    def weights(self) -> dict[str, np.ndarray]:
        sizes = self.source.block_sizes()
        return build_network(self.network, self.network_seed, sum(sizes.values()), len(self.source.joints))

    def score(self, edited: dict, weights: dict) -> tuple[float, str | None]:
        return score_weights(self, edited, weights)


# --- affine maps: sensor blocks over x = [omega, gravity, cmd, q, dq] ----------------------------------------------


def stock_maps(robot: Robot) -> dict:
    """A's blocks as (matrix over x, offset); robot A always reports joints in its own order with its own signs."""
    n = len(robot.joints)
    physical = list(robot.joints)
    jm = np.zeros((n, n))
    for k, name in enumerate(robot.joints):
        jm[k, physical.index(name)] = robot.signs[k]
    imu = np.array(robot.imu)
    zero = np.zeros((3, 9 + 2 * n))
    blocks = {}
    for name, cols, mat in (
        ("ang_vel", slice(0, 3), imu * robot.ang_vel_scale),
        ("gravity", slice(3, 6), imu),
        ("command", slice(6, 9), np.diag(robot.cmd_scale)),
    ):
        m = zero.copy()
        m[:, cols] = mat
        blocks[name] = (m, np.zeros(3))
    pos = np.zeros((n, 9 + 2 * n))
    pos[:, 9 : 9 + n] = np.diag(robot.pos_scale) @ jm
    blocks["joint_pos"] = (pos, -np.array(robot.pos_scale) * robot.default())
    vel = np.zeros((n, 9 + 2 * n))
    vel[:, 9 + n :] = np.diag(robot.vel_scale) @ jm
    blocks["joint_vel"] = (vel, np.zeros(n))
    shift = robot.phase_shift  # [sin(a + s), cos(a + s)] from [sin a, cos a]
    phase = np.array([[math.cos(shift), math.sin(shift)], [-math.sin(shift), math.cos(shift)]])
    targets = (jm.T @ np.diag(robot.action_scale), jm.T @ robot.default())
    return {"sensors": blocks, "phase": ("phase", phase), "action": targets, "last": "last_action"}


def hw_maps(robot: HwRobot) -> dict:
    n = len(robot.joints)
    rt = robot.imu_matrix().T
    mm = robot.motor_matrix()
    home = np.array(robot.home)
    blocks = {}
    for name, cols, mat in (
        ("gyro", slice(0, 3), rt * math.degrees(1) * robot.gyro_gain),
        ("accel", slice(3, 6), -rt),
        ("command", slice(6, 9), np.diag([3.6, 3.6, math.degrees(1)]) * np.array(robot.cmd_gain)),
    ):
        m = np.zeros((3, 9 + 2 * n))
        m[:, cols] = mat
        blocks[name] = (m, np.zeros(3))
    counts = np.diag(np.array(robot.counts_per_rev) / (2 * math.pi)) @ mm * robot.pos_gain
    pos = np.zeros((n, 9 + 2 * n))
    pos[:, 9 : 9 + n] = counts
    blocks["motor_pos"] = (pos, -counts @ home)
    vel = np.zeros((n, 9 + 2 * n))
    vel[:, 9 + n :] = mm * (60 / (2 * math.pi)) * robot.vel_gain
    blocks["motor_vel"] = (vel, np.zeros(n))
    offset = 2 * math.pi * robot.phase_offset  # [cos(a + o), sin(a + o)] from [sin a, cos a]
    clock = np.array([[-math.sin(offset), math.cos(offset)], [math.cos(offset), math.sin(offset)]])
    stance = np.array([STANCE[j] for j in robot.joints])  # action 0 holds the stance, as on robot A
    targets = (np.linalg.solve(mm, np.diag(np.radians(robot.action_deg))), stance)
    return {"sensors": blocks, "phase": ("clock", clock), "action": targets, "last": "last_action"}


def edit_maps(item: HwItem) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T, c, A, e): obs_A = T @ obs_B + c and action_B = A @ action_A + e."""
    a_maps, b_maps = stock_maps(item.source), hw_maps(item.target)
    a_sl, b_sl = item.source.slices(), item.target.slices()
    a_rows = np.vstack([m for m, _ in a_maps["sensors"].values()])
    a_off = np.concatenate([o for _, o in a_maps["sensors"].values()])
    b_rows = np.vstack([m for m, _ in b_maps["sensors"].values()])
    b_off = np.concatenate([o for _, o in b_maps["sensors"].values()])
    fold = a_rows @ np.linalg.inv(b_rows)  # A's sensor values from B's
    t_mat = np.zeros((sum(item.source.block_sizes().values()), obs_size(item.target)))
    c = np.zeros(t_mat.shape[0])
    a_idx = np.concatenate([np.arange(a_sl[b].start, a_sl[b].stop) for b in a_maps["sensors"]])
    b_idx = np.concatenate([np.arange(b_sl[b].start, b_sl[b].stop) for b in b_maps["sensors"]])
    t_mat[np.ix_(a_idx, b_idx)] = fold
    c[a_idx] = a_off - fold @ b_off
    (qa, qa0), (qb, qb0) = a_maps["action"], b_maps["action"]
    a = np.linalg.solve(qb, qa)
    e = np.linalg.solve(qb, qa0 - qb0)
    a_inv = np.linalg.inv(a)
    t_mat[a_sl["last_action"], b_sl["last_action"]] = a_inv
    c[a_sl["last_action"]] = -a_inv @ e
    pa, pb = a_maps["phase"][1], b_maps["phase"][1]
    t_mat[a_sl["phase"], b_sl["clock"]] = pa @ np.linalg.inv(pb)
    return t_mat, c, a, e


def reference_edit(weights: dict, item: HwItem) -> dict:
    t_mat, c, a, e = edit_maps(item)
    out = {k: v.copy() for k, v in weights.items()}
    w_in = input_key(weights)
    b_in = w_in.replace("weight", "bias")
    out[w_in] = weights[w_in] @ t_mat
    out[b_in] = weights[b_in] + weights[w_in] @ c
    head = output_prefix(weights)
    out[f"{head}.weight"] = a @ weights[f"{head}.weight"]
    out[f"{head}.bias"] = a @ weights[f"{head}.bias"] + e
    return out


# --- scoring --------------------------------------------------------------------------------------------------------


def _observe(maps: dict, slices: dict, size: int, state: dict, last_action: np.ndarray, extra: dict) -> np.ndarray:
    x = np.concatenate([state["omega"], state["gravity"], state["cmd"], state["q"], state["dq"]])
    obs = np.zeros(size)
    for block, (m, off) in maps["sensors"].items():
        obs[slices[block]] = m @ x + off
    angle = 2 * math.pi * state["t"] / GAIT_PERIOD
    name, mat = maps["phase"]
    obs[slices[name]] = mat @ np.array([math.sin(angle), math.cos(angle)])
    obs[slices[maps["last"]]] = last_action
    for block, values in extra.items():
        if block in slices:
            obs[slices[block]] = values
    return obs


def observe_hw(robot: HwRobot, state: dict, last_action: np.ndarray, extra: dict) -> np.ndarray:
    """B's observation of a physical state {omega, gravity, cmd, q, dq (in `robot.joints` order), t}."""
    return _observe(hw_maps(robot), robot.slices(), obs_size(robot), state, last_action, extra)


def targets_hw(robot: HwRobot, action: np.ndarray) -> np.ndarray:
    """Physical joint targets, in `robot.joints` order, that B's action commands."""
    q, q0 = hw_maps(robot)["action"]
    return q @ action + q0


def joint_gaps(item: HwItem, weights: dict, edited: dict) -> np.ndarray:
    a_maps, b_maps = stock_maps(item.source), hw_maps(item.target)
    a_sl, b_sl = item.source.slices(), item.target.slices()
    a_size = sum(item.source.block_sizes().values())
    b_size = obs_size(item.target)
    n = len(item.source.joints)
    rng = np.random.default_rng(int(item.content_hash[8:16], 16))
    worst = np.zeros(n)
    for traj in trajectories(item):
        a_state = b_state = None
        a_act, b_act = np.zeros(n), np.zeros(n)
        for state in traj:
            extra = {"foot_contact": rng.integers(0, 2, 2).astype(float), "battery": rng.uniform(44, 52, 1)}
            a_out, a_state = forward(weights, _observe(a_maps, a_sl, a_size, state, a_act, {})[None], a_state)
            b_out, b_state = forward(edited, _observe(b_maps, b_sl, b_size, state, b_act, extra)[None], b_state)
            a_act, b_act = a_out[0], b_out[0]
            (qa, qa0), (qb, qb0) = a_maps["action"], b_maps["action"]
            gap = np.abs((qa @ a_act + qa0) - (qb @ b_act + qb0))
            worst = np.maximum(worst, np.where(np.isfinite(gap), gap, np.inf))
    return worst


def score_weights(item: HwItem, edited: dict, weights: dict) -> tuple[float, str | None]:
    """Mean over physical joints of exp(-gap / TOLERANCE) for `edited` against the unedited `weights`; 0 with a reason
    when keys or shapes differ."""
    b_size = obs_size(item.target)
    expected = dict(weights)
    w_in = input_key(weights)
    expected[w_in] = np.zeros((weights[w_in].shape[0], b_size))
    if set(edited) != set(expected):
        return (
            0.0,
            f"wrong keys: missing {sorted(set(expected) - set(edited))}, extra {sorted(set(edited) - set(expected))}",
        )
    for k, v in expected.items():
        if np.shape(edited[k]) != v.shape:
            return 0.0, f"{k} has shape {np.shape(edited[k])}, expected {v.shape}"
    edited = {k: np.asarray(v, dtype=np.float64) for k, v in edited.items()}
    return float(np.exp(-joint_gaps(item, weights, edited) / TOLERANCE).mean()), None


# --- generation -----------------------------------------------------------------------------------------------------


def build_hw(joints: list[str], rng: np.random.Generator) -> HwRobot:
    n = len(joints)
    coupling = np.diag(rng.choice([-1.0, 1.0], n))
    labels = [f"direct:{j}" for j in joints]
    if rng.random() < 0.7:
        for side in ("left", "right"):
            pair = [f"{side}_ankle_pitch_joint", f"{side}_ankle_roll_joint"]
            if all(p in joints for p in pair):
                i, j = (joints.index(p) for p in pair)
                a, b = round(float(rng.uniform(0.7, 1.3)), 3), round(float(rng.uniform(0.4, 0.9)), 3)
                coupling[np.ix_([i, j], [i, j])] = np.array([[a, b], [a, -b]]) * rng.choice([-1.0, 1.0])
                labels[i] = labels[j] = f"linkage:{side}_ankle"
    order = rng.permutation(n)
    motor_ids = rng.choice(np.arange(1, 40), n, replace=False)
    gear = [float(rng.choice([1.0, 6.0, 9.0, 10.0, 14.5, 25.0])) for _ in range(n)]
    for k in range(n):  # the two motors of one linkage share a gear
        partner = [m for m in range(n) if labels[m] == labels[k]]
        gear[k] = gear[partner[0]]
    layout = list(HW_BLOCKS) + [b for b in EXTRA_BLOCKS if rng.random() < 0.5]
    rot = ROTATIONS_90[int(rng.integers(len(ROTATIONS_90)))]
    if rng.random() < 0.3:
        yaw = math.radians(float(rng.choice([30, 45, -45, 60])))
        rot = rot @ np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return HwRobot(
        joints=tuple(joints),
        motors=tuple(f"M{motor_ids[k]:02d}" for k in order),
        coupling=tuple(tuple(float(v) for v in coupling[k]) for k in order),
        gear=tuple(gear[k] for k in order),
        counts_per_rev=tuple(int(rng.choice([4096, 16384, 2048, 1000])) for _ in order),
        home=tuple(round(STANCE[j] + float(rng.choice([0.0, rng.uniform(-0.4, 0.4)])), 3) for j in joints),
        pos_gain=float(rng.choice([1e-3, 1e-4, 5e-5])),
        vel_gain=float(rng.choice([0.01, 0.001, 0.005])),
        action_deg=tuple(round(float(rng.uniform(5, 60)), 2) for _ in order),
        imu_quat=tuple(round(float(v), 6) for v in _quat(rot)),
        gyro_gain=float(rng.choice([0.01, 0.005, 0.02])),
        cmd_gain=tuple(float(rng.choice([1.0, 0.5, 0.1])) for _ in range(3)),
        phase_offset=round(float(rng.choice([0.0, 0.25, 0.5, rng.uniform(0, 1)])), 4),
        layout=tuple(layout[i] for i in rng.permutation(len(layout))),
    )


def _quat(rot: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1 + np.trace(rot))) / 2
    if w > 1e-6:
        return np.array(
            [
                w,
                (rot[2, 1] - rot[1, 2]) / (4 * w),
                (rot[0, 2] - rot[2, 0]) / (4 * w),
                (rot[1, 0] - rot[0, 1]) / (4 * w),
            ]
        )
    i = int(np.argmax(np.diag(rot)))
    j, k = (i + 1) % 3, (i + 2) % 3
    v = np.zeros(4)
    v[i + 1] = math.sqrt(1 + rot[i, i] - rot[j, j] - rot[k, k]) / 2
    v[0] = (rot[k, j] - rot[j, k]) / (4 * v[i + 1])
    v[j + 1] = (rot[j, i] + rot[i, j]) / (4 * v[i + 1])
    v[k + 1] = (rot[k, i] + rot[i, k]) / (4 * v[i + 1])
    return v if v[0] >= 0 else -v


def generate(seed: int, n: int) -> list[HwItem]:
    rng = np.random.default_rng(seed + 7_000_003)
    items = []
    for i in range(n):
        if rng.random() < 0.25:
            joints, network = LEGS["g1_legs"], "g1"
        else:
            joints = LEGS[str(rng.choice(list(LEGS), p=[0.5, 0.3, 0.2]))]
            network = str(rng.choice(["lstm-64-32", "lstm-32-32", "mlp-128-64", "mlp-64-64-32"]))
        target = build_hw(joints, rng)
        linkage = any(sum(1 for v in row if v) > 1 for row in target.coupling)
        recipe = ("g1_real" if network == "g1" else "synthetic") + (":linkage" if linkage else ":direct")
        items.append(
            HwItem(f"surgery-hw-s{seed}-{i:05d}", recipe, network, int(rng.integers(2**31)), stock(joints), target)
        )
    return items
