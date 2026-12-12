"""Weight-surgery items: a walking controller, the robot it was trained on (A) and a robot with other conventions (B).

The answer is a program `edit(weights) -> weights` whose output, run on robot B, commands the same physical joint
targets as the original controller on robot A. Every difference between A and B (joint order and signs, units and
scales, IMU mounting, gait-clock offset, observation layout) is affine in the observation and the action, so an exact
edit exists and changes only the first layer and the last one. Scoring drives both controllers through the same
random physical trajectories and compares their physical joint targets joint by joint.
"""

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STANCE = {  # physical default stance, radians (unitree_rl_gym G1 and H1 configs)
    "left_hip_pitch_joint": -0.1,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.3,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": 0.0,
    "left_ankle_joint": -0.2,
    "right_hip_pitch_joint": -0.1,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.3,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.0,
    "right_ankle_joint": -0.2,
}
LEGS = {
    "g1_legs": [
        f"{s}_{j}_joint"
        for s in ("left", "right")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ],
    "h1_legs": [
        f"{s}_{j}_joint" for s in ("left", "right") for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
    ],
    "g1_left_leg": [
        f"left_{j}_joint" for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ],
}
BLOCKS = ("ang_vel", "gravity", "command", "joint_pos", "joint_vel", "last_action", "phase")
GAIT_PERIOD = 0.8
G1_WEIGHTS = Path(__file__).resolve().parent.parent / "controller" / "g1_policy_weights.npz"
G1_WEIGHTS_SHA256 = "105075f0bd08313309c743e260a054cd910cdb4f0039c26b9c6bf76c5be52da2"
TOLERANCE = 0.01  # rad: a joint whose worst target gap is this large scores exp(-1)


@dataclass(frozen=True)
class Robot:
    """How one robot presents itself to the controller. Lists run over the robot's joints in its own order."""

    joints: tuple[str, ...]
    signs: tuple[float, ...]  # reported angle = sign * physical angle
    pos_scale: tuple[float, ...]
    vel_scale: tuple[float, ...]
    action_scale: tuple[float, ...]
    imu: tuple[tuple[float, ...], ...]  # reported vector = imu @ body-frame vector
    ang_vel_scale: float
    cmd_scale: tuple[float, float, float]
    phase_shift: float
    layout: tuple[str, ...]  # observation blocks in order

    def default(self) -> np.ndarray:
        return np.array(self.signs) * np.array([STANCE[j] for j in self.joints])

    def block_sizes(self) -> dict[str, int]:
        n = len(self.joints)
        return {"ang_vel": 3, "gravity": 3, "command": 3, "joint_pos": n, "joint_vel": n, "last_action": n, "phase": 2}

    def slices(self) -> dict[str, slice]:
        sizes, out, start = self.block_sizes(), {}, 0
        for block in self.layout:
            out[block] = slice(start, start + sizes[block])
            start += sizes[block]
        return out

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @staticmethod
    def from_dict(d: dict) -> "Robot":
        return Robot(
            **{
                k: tuple(map(tuple, v)) if k == "imu" else (tuple(v) if isinstance(v, list) else v)
                for k, v in d.items()
            }
        )


@dataclass(frozen=True)
class Item:
    item_id: str
    recipe: str
    network: str  # "g1" (Unitree's weights), "lstm-<hidden>-<mlp>" or "mlp-<h1>-<h2>"
    network_seed: int
    source: Robot
    target: Robot

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            [self.network, self.network_seed, self.source.to_dict(), self.target.to_dict()], sort_keys=True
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

    def weights(self) -> dict[str, np.ndarray]:
        return build_network(self.network, self.network_seed, *network_dims(self))

    def score(self, edited: dict, weights: dict) -> tuple[float, str | None]:
        return score_weights(self, edited, weights)

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(
            d["item_id"],
            d["recipe"],
            d["network"],
            d["network_seed"],
            Robot.from_dict(d["source"]),
            Robot.from_dict(d["target"]),
        )


# --- networks -----------------------------------------------------------------------------------------------------


def input_key(weights: dict) -> str:
    return "lstm.weight_ih_l0" if "lstm.weight_ih_l0" in weights else "mlp.0.weight"


def output_prefix(weights: dict) -> str:
    prefix = "actor" if "lstm.weight_ih_l0" in weights else "mlp"
    layer = 0
    while f"{prefix}.{layer + 2}.weight" in weights:
        layer += 2
    return f"{prefix}.{layer}"


def build_network(network: str, seed: int, obs_dim: int, act_dim: int) -> dict[str, np.ndarray]:
    if network == "g1":
        raw = G1_WEIGHTS.read_bytes()
        if hashlib.sha256(raw).hexdigest() != G1_WEIGHTS_SHA256:
            raise ValueError(f"{G1_WEIGHTS.name} does not match G1_WEIGHTS_SHA256; restore the committed file")
        return {k: v.astype(np.float64) for k, v in np.load(io.BytesIO(raw)).items()}
    rng = np.random.default_rng(seed)
    kind, *sizes = network.split("-")

    def dense(n_out: int, n_in: int) -> tuple[np.ndarray, np.ndarray]:
        return rng.normal(0, 1 / np.sqrt(n_in), (n_out, n_in)), rng.normal(0, 0.1, n_out)

    weights = {}
    if kind == "lstm":
        hidden, mlp = int(sizes[0]), int(sizes[1])
        weights["lstm.weight_ih_l0"], weights["lstm.bias_ih_l0"] = dense(4 * hidden, obs_dim)
        weights["lstm.weight_hh_l0"], weights["lstm.bias_hh_l0"] = dense(4 * hidden, hidden)
        weights["actor.0.weight"], weights["actor.0.bias"] = dense(mlp, hidden)
        weights["actor.2.weight"], weights["actor.2.bias"] = dense(act_dim, mlp)
    else:
        widths = [obs_dim, *map(int, sizes), act_dim]
        for i, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            weights[f"mlp.{2 * i}.weight"], weights[f"mlp.{2 * i}.bias"] = dense(n_out, n_in)
    return weights


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def forward(weights: dict, obs: np.ndarray, state: tuple | None) -> tuple[np.ndarray, tuple | None]:
    """One control step on a batch of observations (B, obs_dim). LSTM gate order i, f, g, o as in PyTorch."""
    if "lstm.weight_ih_l0" in weights:
        hidden = weights["lstm.weight_hh_l0"].shape[1]
        h, c = state if state is not None else (np.zeros((len(obs), hidden)), np.zeros((len(obs), hidden)))
        gates = obs @ weights["lstm.weight_ih_l0"].T + weights["lstm.bias_ih_l0"]
        gates = gates + h @ weights["lstm.weight_hh_l0"].T + weights["lstm.bias_hh_l0"]
        i, f, g, o = np.split(gates, 4, axis=-1)
        sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
        c = sig(f) * c + sig(i) * np.tanh(g)
        h = sig(o) * np.tanh(c)
        x, prefix, state = h, "actor", (h, c)
    else:
        x, prefix = obs, "mlp"
    layer = 0
    while f"{prefix}.{layer}.weight" in weights:
        x = x @ weights[f"{prefix}.{layer}.weight"].T + weights[f"{prefix}.{layer}.bias"]
        if f"{prefix}.{layer + 2}.weight" in weights:
            x = _elu(x)
        layer += 2
    return x, state


# --- robots and the physics they report ---------------------------------------------------------------------------


def joint_matrix(robot: Robot, physical: list[str]) -> np.ndarray:
    """Signed selection: reported joint values (robot order) = J @ physical values (canonical order)."""
    j = np.zeros((len(robot.joints), len(physical)))
    for k, name in enumerate(robot.joints):
        j[k, physical.index(name)] = robot.signs[k]
    return j


def observe(robot: Robot, physical: list[str], state: dict, last_action: np.ndarray) -> np.ndarray:
    jm = joint_matrix(robot, physical)
    imu = np.array(robot.imu)
    angle = 2 * np.pi * state["t"] / GAIT_PERIOD + robot.phase_shift
    values = {
        "ang_vel": imu @ state["omega"] * robot.ang_vel_scale,
        "gravity": imu @ state["gravity"],
        "command": state["cmd"] * np.array(robot.cmd_scale),
        "joint_pos": (jm @ state["q"] - robot.default()) * np.array(robot.pos_scale),
        "joint_vel": jm @ state["dq"] * np.array(robot.vel_scale),
        "last_action": last_action,
        "phase": np.array([np.sin(angle), np.cos(angle)]),
    }
    return np.concatenate([values[b] for b in robot.layout])


def physical_targets(robot: Robot, physical: list[str], action: np.ndarray) -> np.ndarray:
    reported = action * np.array(robot.action_scale) + robot.default()
    return joint_matrix(robot, physical).T @ reported


def edit_maps(item: Item) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(T, c, A, e) with obs_A = T @ obs_B + c and action_B = A @ action_A + e."""
    src, tgt = item.source, item.target
    physical = list(src.joints)
    r = joint_matrix(src, physical) @ joint_matrix(tgt, physical).T  # B-reported joint values -> A-reported
    a = np.diag(1 / np.array(tgt.action_scale)) @ r.T @ np.diag(src.action_scale)
    e = (r.T @ src.default() - tgt.default()) / np.array(tgt.action_scale)
    a_inv = np.linalg.inv(a)
    imu = np.array(src.imu) @ np.array(tgt.imu).T
    shift = src.phase_shift - tgt.phase_shift
    blocks = {  # (matrix, offset) mapping B's block to A's block
        "ang_vel": (src.ang_vel_scale / tgt.ang_vel_scale * imu, 0.0),
        "gravity": (imu, 0.0),
        "command": (np.diag(np.array(src.cmd_scale) / np.array(tgt.cmd_scale)), 0.0),
        "joint_pos": (
            np.diag(src.pos_scale) @ r @ np.diag(1 / np.array(tgt.pos_scale)),
            np.array(src.pos_scale) * (r @ tgt.default() - src.default()),
        ),
        "joint_vel": (np.diag(src.vel_scale) @ r @ np.diag(1 / np.array(tgt.vel_scale)), 0.0),
        "last_action": (a_inv, -a_inv @ e),
        "phase": (np.array([[np.cos(shift), np.sin(shift)], [-np.sin(shift), np.cos(shift)]]), 0.0),
    }
    s_sl, t_sl = src.slices(), tgt.slices()
    n_obs = sum(src.block_sizes()[b] for b in src.layout)
    t_mat, c = np.zeros((n_obs, n_obs)), np.zeros(n_obs)
    for block, (m, off) in blocks.items():
        t_mat[s_sl[block], t_sl[block]] = m
        c[s_sl[block]] = off
    return t_mat, c, a, e


def reference_edit(weights: dict, item: Item) -> dict:
    """The exact edit: obs_A = T @ obs_B + c folds into the first layer, action_B = A @ action_A + e into the last."""
    t_mat, c, a, e = edit_maps(item)
    out = {k: v.copy() for k, v in weights.items()}
    w_in, b_in = input_key(weights), input_key(weights).replace("weight", "bias")
    out[w_in] = weights[w_in] @ t_mat
    out[b_in] = weights[b_in] + weights[w_in] @ c
    head = output_prefix(weights)
    out[f"{head}.weight"] = a @ weights[f"{head}.weight"]
    out[f"{head}.bias"] = a @ weights[f"{head}.bias"] + e
    return out


# --- scoring --------------------------------------------------------------------------------------------------------


def trajectories(item: Item, n: int = 4, steps: int = 30) -> list[list[dict]]:
    """Random physical states, the same for both robots; stream fixed by the item."""
    physical = list(item.source.joints)
    rng = np.random.default_rng(int(item.content_hash[:8], 16))
    stance = np.array([STANCE[j] for j in physical])
    out = []
    for _ in range(n):
        cmd = rng.uniform([-0.5, -0.3, -0.5], [1.0, 0.3, 0.5])
        traj = []
        for step in range(steps):
            g = rng.normal([0, 0, -1], 0.15)
            traj.append(
                {
                    "t": step * 0.02,
                    "cmd": cmd,
                    "omega": rng.normal(0, 1.0, 3),
                    "gravity": g / np.linalg.norm(g),
                    "q": stance + rng.normal(0, 0.3, len(physical)),
                    "dq": rng.normal(0, 3.0, len(physical)),
                }
            )
        out.append(traj)
    return out


def joint_gaps(item: Item, weights: dict, edited: dict) -> np.ndarray:
    """Worst physical target gap per joint (canonical order) between the original on A and the edit on B."""
    physical = list(item.source.joints)
    worst = np.zeros(len(physical))
    for traj in trajectories(item):
        s_state = t_state = None
        s_act, t_act = np.zeros(len(physical)), np.zeros(len(physical))
        for state in traj:
            s_out, s_state = forward(weights, observe(item.source, physical, state, s_act)[None], s_state)
            t_out, t_state = forward(edited, observe(item.target, physical, state, t_act)[None], t_state)
            s_act, t_act = s_out[0], t_out[0]
            gap = np.abs(
                physical_targets(item.source, physical, s_act) - physical_targets(item.target, physical, t_act)
            )
            worst = np.maximum(worst, np.where(np.isfinite(gap), gap, np.inf))
    return worst


def score_weights(item: Item, edited: dict, weights: dict) -> tuple[float, str | None]:
    """Mean over joints of exp(-gap / TOLERANCE) for `edited` against the unedited `weights`; 0 with a reason when keys
    or shapes differ."""
    if set(edited) != set(weights):
        return (
            0.0,
            f"wrong keys: missing {sorted(set(weights) - set(edited))}, extra {sorted(set(edited) - set(weights))}",
        )
    for k, v in weights.items():
        if np.shape(edited[k]) != v.shape:
            return 0.0, f"{k} has shape {np.shape(edited[k])}, expected {v.shape}"
    edited = {k: np.asarray(v, dtype=np.float64) for k, v in edited.items()}
    gaps = joint_gaps(item, weights, edited)
    return float(np.exp(-gaps / TOLERANCE).mean()), None


def network_dims(item: Item) -> tuple[int, int]:
    sizes = item.source.block_sizes()
    return sum(sizes[b] for b in item.source.layout), len(item.source.joints)


# --- item generation ------------------------------------------------------------------------------------------------

CHANGES = ("reorder", "signs", "units", "imu", "phase", "layout", "action_scale", "obs_scales")
RECIPE_WEIGHTS = {**dict.fromkeys(CHANGES, 1.0), "combo": 3.0, "all": 1.5, "both_changed": 1.5, "g1_real": 2.0}


def stock(joints: list[str]) -> Robot:
    n = len(joints)
    return Robot(
        joints=tuple(joints),
        signs=(1.0,) * n,
        pos_scale=(1.0,) * n,
        vel_scale=(0.05,) * n,
        action_scale=(0.25,) * n,
        imu=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ang_vel_scale=0.25,
        cmd_scale=(2.0, 2.0, 0.25),
        phase_shift=0.0,
        layout=BLOCKS,
    )


def _derange(rng: np.random.Generator, n: int) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).any():
            return p


def _apply(robot: Robot, change: str, rng: np.random.Generator) -> Robot:
    n = len(robot.joints)
    d = robot.to_dict()
    if change == "reorder":
        p = _derange(rng, n)
        for key in ("joints", "signs", "pos_scale", "vel_scale", "action_scale"):
            d[key] = tuple(d[key][i] for i in p)
    elif change == "signs":
        flip = rng.choice(n, size=int(rng.integers(2, max(3, n // 2 + 1))), replace=False)
        d["signs"] = tuple(-s if i in flip else s for i, s in enumerate(d["signs"]))
    elif change == "units":
        deg = float(np.degrees(1.0))
        subset = np.ones(n, bool) if rng.random() < 0.6 else rng.random(n) < 0.5
        d["pos_scale"] = tuple(round(s * deg, 6) if m else s for s, m in zip(d["pos_scale"], subset, strict=True))
        d["vel_scale"] = tuple(round(s * float(rng.choice([deg, 0.5, 2.0])), 6) for s in d["vel_scale"])
    elif change == "imu":
        choices = [np.diag([-1.0, -1.0, 1.0]), np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])]
        m = (
            choices[int(rng.integers(2))]
            if rng.random() < 0.5
            else np.diag(rng.choice([-1.0, 1.0], 3))[_derange(rng, 3)]
        )
        d["imu"] = tuple(map(tuple, (m @ np.array(robot.imu)).tolist()))
    elif change == "phase":
        d["phase_shift"] = round(
            float(robot.phase_shift + rng.choice([np.pi / 2, np.pi, -np.pi / 2, rng.uniform(-3, 3)])), 6
        )
    elif change == "layout":
        d["layout"] = tuple(robot.layout[i] for i in _derange(rng, len(robot.layout)))
    elif change == "action_scale":
        if rng.random() < 0.5:
            d["action_scale"] = (float(rng.choice([0.5, 0.125, 1.0])),) * n
        else:
            d["action_scale"] = tuple(round(float(rng.uniform(0.1, 0.6)), 3) for _ in range(n))
    elif change == "obs_scales":
        d["ang_vel_scale"] = float(rng.choice([1.0, 0.5, 0.125]))
        d["cmd_scale"] = tuple(float(rng.choice([1.0, 2.0, 0.5])) for _ in range(3))
    return Robot.from_dict(d)


def build_item(item_id: str, recipe: str, rng: np.random.Generator) -> Item:
    if recipe == "g1_real":
        joints, network = LEGS["g1_legs"], "g1"
    else:
        joints = LEGS[str(rng.choice(list(LEGS), p=[0.5, 0.3, 0.2]))]
        network = str(rng.choice(["lstm-64-32", "lstm-32-32", "mlp-128-64", "mlp-64-64-32"]))
    source = target = stock(joints)
    if recipe == "both_changed":
        for change in rng.choice(CHANGES, size=2, replace=False):
            source = _apply(source, str(change), rng)
        target = source
    if recipe in CHANGES:
        changes = [recipe]
    elif recipe == "all":
        changes = list(CHANGES)
    else:
        changes = list(rng.choice(CHANGES, size=int(rng.integers(3, 5)), replace=False))
    for change in rng.permutation(changes):
        target = _apply(target, str(change), rng)
    label = recipe if recipe in CHANGES else f"{recipe}:" + "+".join(sorted(changes))
    return Item(item_id, label, network, int(rng.integers(2**31)), source, target)


def generate(seed: int, n: int) -> list[Item]:
    rng = np.random.default_rng(seed)
    names, weights = list(RECIPE_WEIGHTS), np.array(list(RECIPE_WEIGHTS.values()))
    recipes = rng.choice(names, size=n, p=weights / weights.sum())
    return [build_item(f"surgery-s{seed}-{i:05d}", str(r), rng) for i, r in enumerate(recipes)]


def find_overlap(train: list[Item], held_out: list[Item]) -> list[tuple[str, str]]:
    seen = {item.content_hash: item.item_id for item in held_out}
    return [(item.item_id, seen[item.content_hash]) for item in train if item.content_hash in seen]
