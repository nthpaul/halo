"""Offline check that kinematics.py matches MuJoCo: link rotations of the real Menagerie legs and of generated chains.

    uv run --no-project --with mujoco --with numpy python check_against_mujoco.py --menagerie <mujoco_menagerie checkout>

Nothing else imports mujoco; the scorer runs on numpy alone.
"""

import argparse
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from items import generate, load_base
from kinematics import Chain, body_rotations, to_mjcf

logger = logging.getLogger(__name__)

MENAGERIE_FILES = {"g1": "unitree_g1/g1.xml", "h1": "unitree_h1/h1.xml"}
TOLERANCE = 1e-6


def _pelvis_frame_rotations(model: mujoco.MjModel, data: mujoco.MjData, chain: Chain, q: np.ndarray) -> np.ndarray:
    """MuJoCo's rotation of each chain body relative to the pelvis, for each pose."""
    addr = [model.jnt_qposadr[model.joint(j.name).id] for j in chain.joints]
    ids = [model.body(b.name).id for b in chain.bodies]
    out = np.empty((len(q), len(ids), 3, 3))
    for n, row in enumerate(q):
        data.qpos[:] = model.qpos0
        data.qpos[addr] = row
        mujoco.mj_kinematics(model, data)
        mats = data.xmat[ids].reshape(-1, 3, 3)
        out[n] = mats[0].T @ mats
    return out


def _max_error(model: mujoco.MjModel, chain: Chain, rng: np.random.Generator, n: int) -> float:
    q = rng.uniform(chain.lower, chain.upper, (n, len(chain.joints)))
    expected = _pelvis_frame_rotations(model, mujoco.MjData(model), chain, q)
    return float(np.abs(body_rotations(chain, q) - expected).max())


def _loadable(chain: Chain) -> mujoco.MjModel:
    """MJCF of a generated chain with unit inertia on each moving body, so MuJoCo compiles it."""
    root = ET.fromstring(to_mjcf(chain))
    for body in root.iter("body"):
        if body.find("joint") is not None:
            body.insert(0, ET.Element("inertial", pos="0 0 0", mass="1", diaginertia="0.01 0.01 0.01"))
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menagerie", type=Path, required=True)
    parser.add_argument("--poses", type=int, default=1000)
    parser.add_argument("--items", type=int, default=54)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = np.random.default_rng(0)
    worst = 0.0
    for name, rel in MENAGERIE_FILES.items():
        err = _max_error(mujoco.MjModel.from_xml_path(str(args.menagerie / rel)), load_base(name), rng, args.poses)
        logger.info("menagerie %s: max rotation error %.2e over %d poses", rel, err, args.poses)
        worst = max(worst, err)
    chains = [c for it in generate(0, args.items) for c in (it.source, it.target)]
    gen_worst = max(_max_error(_loadable(c), c, rng, args.poses // 2) for c in chains)
    logger.info(
        "generated: max rotation error %.2e over %d chains x %d poses", gen_worst, len(chains), args.poses // 2
    )
    worst = max(worst, gen_worst)
    status = "PASS" if worst < TOLERANCE else "FAIL"
    print(f"{status} max rotation error {worst:.2e} (tolerance {TOLERANCE:g})")  # noqa: T201
    if worst >= TOLERANCE:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
