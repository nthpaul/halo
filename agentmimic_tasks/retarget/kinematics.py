"""Leg chains and forward kinematics in plain numpy, following MuJoCo's conventions.

A chain is a pelvis followed by hinge-jointed bodies, each the only child of the one before. Body quat is (w, x, y, z);
a hinge turns its body about the joint axis (body frame) by q - ref. Rotations are expressed in the pelvis frame.
"""

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

logger = logging.getLogger(__name__)

LINKS = ("thigh", "shank", "foot")


class Kind(StrEnum):
    HIP_PITCH = "hip_pitch"
    HIP_ROLL = "hip_roll"
    HIP_YAW = "hip_yaw"
    KNEE = "knee"
    ANKLE_PITCH = "ankle_pitch"
    ANKLE_ROLL = "ankle_roll"


@dataclass(frozen=True)
class Joint:
    name: str
    kind: Kind
    axis: tuple[float, float, float]
    range: tuple[float, float]
    ref: float = 0.0


@dataclass(frozen=True)
class Body:
    name: str
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    joint: Joint | None


@dataclass(frozen=True)
class Chain:
    model: str
    bodies: tuple[Body, ...]

    @property
    def joints(self) -> list[Joint]:
        return [b.joint for b in self.bodies if b.joint is not None]

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def lower(self) -> np.ndarray:
        return np.array([j.range[0] for j in self.joints])

    @property
    def upper(self) -> np.ndarray:
        return np.array([j.range[1] for j in self.joints])

    @property
    def rest(self) -> np.ndarray:
        return np.array([j.ref for j in self.joints])

    def link_bodies(self) -> dict[str, int]:
        """Body index of each compared link: thigh holds the 3rd joint, shank the 4th (knee), foot is the last body."""
        holders = [i for i, b in enumerate(self.bodies) if b.joint is not None]
        return {"thigh": holders[2], "shank": holders[3], "foot": len(self.bodies) - 1}

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "bodies": [
                {
                    "name": b.name,
                    "pos": list(b.pos),
                    "quat": list(b.quat),
                    "joint": None
                    if b.joint is None
                    else {
                        "name": b.joint.name,
                        "kind": str(b.joint.kind),
                        "axis": list(b.joint.axis),
                        "range": list(b.joint.range),
                        "ref": b.joint.ref,
                    },
                }
                for b in self.bodies
            ],
        }

    @staticmethod
    def from_dict(d: dict) -> "Chain":
        bodies = []
        for b in d["bodies"]:
            j = b["joint"]
            joint = None
            if j is not None:
                joint = Joint(j["name"], Kind(j["kind"]), tuple(j["axis"]), tuple(j["range"]), j["ref"])
            bodies.append(Body(b["name"], tuple(b["pos"]), tuple(b["quat"]), joint))
        return Chain(d["model"], tuple(bodies))


def kind_from_name(name: str) -> Kind:
    for kind in Kind:
        if kind.value in name:
            return kind
    if "ankle" in name:
        return Kind.ANKLE_PITCH
    raise ValueError(f"cannot infer joint kind from {name!r}")


def _floats(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    return default if text is None else tuple(float(v) for v in text.split())


def parse_mjcf(text: str) -> Chain:
    """Parse a leg chain from MJCF: worldbody > pelvis > one nested body per hinge joint."""
    root = ET.fromstring(text)
    node = root.find("worldbody/body")
    if node is None:
        raise ValueError("no worldbody/body")
    bodies = [Body(node.get("name", "pelvis"), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), None)]
    while (node := node.find("body")) is not None:
        joint = None
        if (j := node.find("joint")) is not None:
            name = j.get("name", "")
            joint = Joint(
                name=name,
                kind=kind_from_name(name),
                axis=_floats(j.get("axis"), (0.0, 0.0, 1.0)),
                range=_floats(j.get("range"), (-math.pi, math.pi)),
                ref=float(j.get("ref", 0.0)),
            )
        pos = _floats(node.get("pos"), (0.0, 0.0, 0.0))
        quat = _floats(node.get("quat"), (1.0, 0.0, 0.0, 0.0))
        bodies.append(Body(node.get("name", ""), pos, quat, joint))
    return Chain(root.get("model", ""), tuple(bodies))


def _num(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _fmt(values, digits: int) -> str:
    return " ".join(_num(v, digits) for v in values)


def to_mjcf(chain: Chain, digits: int = 9, labels: dict[int, str] | None = None, wrap: bool = True) -> str:
    """Render a chain as nested MJCF bodies. `labels` adds a link="..." attribute to the given body indices."""
    labels = labels or {}
    lines = []
    for depth, body in enumerate(chain.bodies):
        attrs = f'name="{body.name}"'
        if depth > 0:
            attrs += f' pos="{_fmt(body.pos, digits)}"'
            if tuple(body.quat) != (1.0, 0.0, 0.0, 0.0):
                attrs += f' quat="{_fmt(body.quat, digits)}"'
        if depth in labels:
            attrs += f' link="{labels[depth]}"'
        pad = " " * depth
        lines.append(f"{pad}<body {attrs}>")
        if (j := body.joint) is not None:
            ref = f' ref="{_num(j.ref, digits)}"' if j.ref else ""
            lines.append(
                f'{pad} <joint name="{j.name}" axis="{_fmt(j.axis, digits)}" range="{_fmt(j.range, digits)}"{ref}/>'
            )
    lines += [" " * d + "</body>" for d in reversed(range(len(chain.bodies)))]
    body_xml = "\n".join(lines)
    if not wrap:
        return body_xml
    return f'<mujoco model="{chain.model}">\n<compiler angle="radian"/>\n<worldbody>\n{body_xml}\n</worldbody>\n</mujoco>\n'


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def axis_angle(axis, angles: np.ndarray) -> np.ndarray:
    """Rotations about a fixed axis, one per angle: (N,) -> (N, 3, 3), by Rodrigues' formula."""
    u = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    s = np.sin(angles)[:, None, None]
    c = np.cos(angles)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def body_rotations(chain: Chain, q: np.ndarray) -> np.ndarray:
    """World (pelvis-frame) rotation of every body for each pose: q (N, ndof) -> (N, nbodies, 3, 3)."""
    q = np.atleast_2d(np.asarray(q, dtype=float))
    rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    out = [rot]
    col = 0
    for body in chain.bodies[1:]:
        rot = rot @ quat_to_mat(body.quat)
        if body.joint is not None:
            rot = rot @ axis_angle(body.joint.axis, q[:, col] - body.joint.ref)
            col += 1
        out.append(rot)
    return np.stack(out, axis=1)


def link_deltas(chain: Chain, q: np.ndarray) -> np.ndarray:
    """Each compared link's rotation relative to its rest pose, R(q) R(rest)^T: (N, ndof) -> (N, 3, 3, 3)."""
    idx = list(chain.link_bodies().values())
    rot = body_rotations(chain, q)[:, idx]
    rest = body_rotations(chain, chain.rest[None])[0, idx]
    return rot @ np.swapaxes(rest, -1, -2)


def rotation_angle(r: np.ndarray) -> np.ndarray:
    """Geodesic angle of rotation matrices (..., 3, 3), stable near 0 and pi."""
    cos = (np.trace(r, axis1=-2, axis2=-1) - 1) / 2
    vee = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    return np.arctan2(np.linalg.norm(vee, axis=-1) / 2, cos)


def rotation_vector(r: np.ndarray) -> np.ndarray:
    """Log map of rotation matrices (..., 3, 3) -> (..., 3); accurate away from angle pi."""
    angle = rotation_angle(r)
    vee = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], -1)
    sin = np.sin(angle)
    scale = np.where(sin > 1e-8, angle / (2 * np.where(sin > 1e-8, sin, 1.0)), 0.5)
    return vee * scale[..., None]
