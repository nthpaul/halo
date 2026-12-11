"""Deterministic retargeting items: a source and a target leg chain built from real Unitree legs plus variants.

`generate(seed, n)` cycles through RECIPES; every variant parameter is drawn from a generator seeded by (seed, index),
so a new seed yields new items. `find_overlap` compares items by content hash.
"""

import argparse
import hashlib
import json
import logging
import math
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
from kinematics import Body, Chain, Joint, Kind, parse_mjcf

logger = logging.getLogger(__name__)

ROBOTS_DIR = Path(__file__).resolve().parent / "robots"
BASE_FILES = {"g1": "unitree_g1_left_leg.xml", "h1": "unitree_h1_left_leg.xml"}
RECIPES = ("rename", "tilt", "ankle_swap", "hip_perm", "flip", "offset", "h2_like", "cross_robot", "combo")
NAME_STYLES = ("j{i}", "L_LEG_{i}", "leg_l_{i}", "lq{i}", "motor_{i}", "act{i}_l")


@dataclass(frozen=True)
class Item:
    item_id: str
    recipe: str
    source: Chain
    target: Chain

    @property
    def content_hash(self) -> str:
        payload = json.dumps(
            [_rounded(self.source.to_dict()), _rounded(self.target.to_dict())], sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "recipe": self.recipe,
            "content_hash": self.content_hash,
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
        }

    @staticmethod
    def from_dict(d: dict) -> "Item":
        return Item(d["item_id"], d["recipe"], Chain.from_dict(d["source"]), Chain.from_dict(d["target"]))


def _rounded(obj):
    if isinstance(obj, float):
        return round(obj, 9) + 0.0
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v) for v in obj]
    return obj


@cache
def load_base(name: str) -> Chain:
    return parse_mjcf((ROBOTS_DIR / BASE_FILES[name]).read_text())


def _with_joints(chain: Chain, joints: list[Joint]) -> Chain:
    """Put `joints` on the jointed bodies of `chain`, in order."""
    it = iter(joints)
    bodies = tuple(b if b.joint is None else replace(b, joint=next(it)) for b in chain.bodies)
    return replace(chain, bodies=bodies)


def tilt_hip_pitch(chain: Chain, degrees: float) -> Chain:
    """Tilt the hip-pitch axis about x, as on the Unitree H2 (30 degrees)."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    joints = []
    for j in chain.joints:
        if j.kind == Kind.HIP_PITCH:
            x, y, z = j.axis
            j = replace(j, axis=(x, c * y - s * z, s * y + c * z))
        joints.append(j)
    return _with_joints(chain, joints)


def swap_ankle(chain: Chain) -> Chain:
    """Chain ankle roll before ankle pitch (the two ankle bodies keep their frames)."""
    joints = chain.joints
    if [j.kind for j in joints[-2:]] != [Kind.ANKLE_PITCH, Kind.ANKLE_ROLL]:
        raise ValueError("swap_ankle needs a pitch-then-roll ankle")
    return _with_joints(chain, joints[:-2] + [joints[-1], joints[-2]])


def permute_hip(chain: Chain, order: list[int]) -> Chain:
    joints = chain.joints
    return _with_joints(chain, [joints[i] for i in order] + joints[3:])


def flip_axes(chain: Chain, mask: list[bool]) -> Chain:
    joints = [
        replace(j, axis=tuple(-a + 0.0 for a in j.axis), range=(-j.range[1], -j.range[0]), ref=-j.ref) if flip else j
        for j, flip in zip(chain.joints, mask, strict=True)
    ]
    return _with_joints(chain, joints)


def offset_rest(chain: Chain, offsets: list[float]) -> Chain:
    """Shift each joint's zero: the drawn pose now sits at q = ref + offset, and the range moves with it."""
    joints = [
        replace(j, ref=j.ref + d, range=(j.range[0] + d, j.range[1] + d))
        for j, d in zip(chain.joints, offsets, strict=True)
    ]
    return _with_joints(chain, joints)


def scale_links(chain: Chain, factors: list[float]) -> Chain:
    bodies = [chain.bodies[0]] + [
        replace(b, pos=tuple(p * f for p in b.pos)) for b, f in zip(chain.bodies[1:], factors, strict=True)
    ]
    return replace(chain, bodies=tuple(bodies))


def rename(chain: Chain, rng: np.random.Generator) -> Chain:
    """Replace joint and link names with an opaque style, so names no longer reveal the joint kind."""
    style = NAME_STYLES[rng.integers(len(NAME_STYLES))]
    tag = "".join(rng.choice(list("abcdefghkmnpqrstuvwxyz"), 2))
    start = int(rng.integers(0, 3))
    bodies = [chain.bodies[0]]
    for i, b in enumerate(chain.bodies[1:]):
        joint = b.joint if b.joint is None else replace(b.joint, name=style.format(i=i + start) + f"_{tag}")
        bodies.append(Body(f"link_{tag}{i + start}", b.pos, b.quat, joint))
    return replace(chain, bodies=tuple(bodies))


def _random_offsets(chain: Chain, rng: np.random.Generator) -> list[float]:
    count = int(rng.integers(1, 4))
    picked = set(rng.choice(len(chain.joints), count, replace=False).tolist())
    return [
        float(rng.choice([-1, 1]) * rng.uniform(0.1, 0.5)) if i in picked else 0.0 for i in range(len(chain.joints))
    ]


def _random_flip(chain: Chain, rng: np.random.Generator) -> list[bool]:
    mask = rng.random(len(chain.joints)) < 0.4
    if not mask.any():
        mask[rng.integers(len(mask))] = True
    return mask.tolist()


def _random_perm(rng: np.random.Generator) -> list[int]:
    while (order := rng.permutation(3).tolist()) == [0, 1, 2]:
        pass
    return order


def build_item(item_id: str, recipe: str, rng: np.random.Generator) -> Item:
    """Build one item of `recipe`; every random choice comes from `rng`."""
    src_name = str(rng.choice(list(BASE_FILES)))
    tgt_name = src_name
    if recipe in ("ankle_swap", "h2_like"):
        tgt_name = "g1"
    if recipe == "h2_like":
        src_name = "g1"
    if recipe == "cross_robot":
        tgt_name = "h1" if src_name == "g1" else "g1"
    target = load_base(tgt_name)
    tags = [] if src_name == tgt_name else [f"{src_name}->{tgt_name}"]
    ops: list[str] = {
        "rename": ["rename"],
        "tilt": ["tilt"],
        "ankle_swap": ["ankle_swap"],
        "hip_perm": ["hip_perm"],
        "flip": ["flip"],
        "offset": ["offset"],
        "h2_like": ["tilt30", "ankle_swap"],
        "cross_robot": [str(rng.choice(["flip", "offset", "rename"]))],
    }.get(recipe, [])
    if recipe == "combo":
        pool = ["tilt", "hip_perm", "flip", "offset"] + (["ankle_swap"] if tgt_name == "g1" else [])
        ops = sorted(rng.choice(pool, int(rng.integers(2, 4)), replace=False).tolist())
        if rng.random() < 0.5:
            ops.append("rename")
    for op in ops:
        if op in ("tilt", "tilt30"):
            deg = 30.0 if op == "tilt30" else float(rng.choice([-1, 1]) * rng.uniform(10, 45))
            target = tilt_hip_pitch(target, deg)
            tags.append(f"tilt({deg:.1f})")
        elif op == "ankle_swap":
            target = swap_ankle(target)
            tags.append(op)
        elif op == "hip_perm":
            order = _random_perm(rng)
            target = permute_hip(target, order)
            tags.append(f"hip_perm({''.join(map(str, order))})")
        elif op == "flip":
            mask = _random_flip(target, rng)
            target = flip_axes(target, mask)
            tags.append(f"flip({''.join('1' if m else '0' for m in mask)})")
        elif op == "offset":
            target = offset_rest(target, _random_offsets(target, rng))
            tags.append(op)
        elif op == "rename":
            target = rename(target, rng)
            tags.append(op)
    factor = float(rng.uniform(1.15, 1.3) if recipe == "h2_like" else rng.uniform(0.8, 1.3))
    target = scale_links(target, list(factor * rng.uniform(0.95, 1.05, len(target.bodies) - 1)))
    tags.append(f"scale({factor:.2f})")
    source = replace(load_base(src_name), model="source")
    target = replace(target, model="h2_like" if recipe == "h2_like" else "target")
    return Item(item_id, f"{recipe}:" + "+".join(tags), source, target)


def generate(seed: int, n: int) -> list[Item]:
    """`n` items cycling through RECIPES; item i draws from default_rng([seed, i])."""
    return [
        build_item(f"retarget-s{seed}-{i:05d}", RECIPES[i % len(RECIPES)], np.random.default_rng([seed, i]))
        for i in range(n)
    ]


def find_overlap(train: list[Item], held_out: list[Item]) -> list[tuple[str, str]]:
    """(train item_id, held-out item_id) pairs that share content or an item_id."""
    by_hash = {it.content_hash: it.item_id for it in train}
    ids = {it.item_id for it in train}
    pairs = [(by_hash[it.content_hash], it.item_id) for it in held_out if it.content_hash in by_hash]
    pairs += [(it.item_id, it.item_id) for it in held_out if it.item_id in ids and it.content_hash not in by_hash]
    return pairs


def save_jsonl(items: list[Item], path: Path) -> None:
    path.write_text("".join(json.dumps(it.to_dict()) + "\n" for it in items))


def load_jsonl(path: Path) -> list[Item]:
    return [Item.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    items = generate(args.seed, args.n)
    save_jsonl(items, args.out)
    print(f"wrote {len(items)} items to {args.out}")  # noqa: T201


if __name__ == "__main__":
    main()
