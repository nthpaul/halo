"""Walk G1 repairs in MuJoCo, using only numeric arrays saved by the remote answer checker.

Pass the pinned Unitree g1_description/scene.xml, surgery_hw items.jsonl, and a weights directory containing
{base,trained}/seed{0,1,2}/<item_id>.npz. The sampling seed also sets the initial physical perturbation. Missing
edits count as failures. Each item's rewired baseline and analytic control use the same start and electronics.
"""

import argparse
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import mujoco
import numpy as np
from g1_interface import Interface
from g1_policy import JOINTS, OBS_DIM
from g1_sim import DECIMATION, SIM_DT, physical_state, rollout, rollout_controller
from walking_stats import ARMS, SEEDS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surgery"))
import surgery_hw  # noqa: E402

logger = logging.getLogger(__name__)
DURATION = 10.0
MIN_PROGRESS = 0.9
SANITY_TOLERANCE = 1e-6
CONTROL_DT = SIM_DT * DECIMATION
HW_EXTRA = {"foot_contact": np.zeros(2), "battery": np.array([48.0])}  # constant sensors absent from the original


def load_items(path: Path) -> dict[str, surgery_hw.HwItem]:
    """Refuse malformed or duplicate cases before collecting any walking results."""
    items = {}
    hashes = set()
    for line in path.read_text().splitlines():
        raw = json.loads(line)
        item = surgery_hw.HwItem.from_dict(raw)
        if not re.fullmatch(r"surgery-hw-s[0-9]+-[0-9]{5}", item.item_id) or item.item_id in items:
            raise ValueError(f"bad or duplicate item ID {item.item_id}")
        if item.network != "g1" or item.target.joints != JOINTS or item.source != surgery_hw.stock(list(JOINTS)):
            raise ValueError(f"{item.item_id} is not the pretrained G1 with both legs")
        if raw["content_hash"] != item.content_hash:
            raise ValueError(f"{item.item_id} differs from its recorded hash")
        if item.content_hash in hashes:
            raise ValueError(f"{item.item_id} duplicates an earlier case")
        hashes.add(item.content_hash)
        items[item.item_id] = item
    if not items:
        raise ValueError("empty G1 item list")
    return items


def load_scene(path: Path) -> mujoco.MjModel:
    model = mujoco.MjModel.from_xml_path(str(path))
    model.opt.timestep = SIM_DT
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != JOINTS or model.nu != len(JOINTS):
        raise ValueError(f"{path} does not have the G1 leg joint order")
    return model


def hardware_observer(robot: surgery_hw.HwRobot, width: int | None = None):
    """Observe robot B. Only the unchanged controller needs truncation or padding to its original width."""

    def observe(data, action, t: float) -> np.ndarray:
        obs = surgery_hw.observe_hw(robot, physical_state(data, t), action, HW_EXTRA)
        return obs if width is None else np.pad(obs, (0, max(0, width - len(obs))))[:width]

    return observe


def _load_edit(path: Path, reference: dict) -> dict:
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("expected an NPZ archive")
    with archive:
        if sorted(archive.files) != sorted(reference):
            raise ValueError("incorrect layer names")
        edited = {}
        for name, expected in reference.items():
            value = archive[name]
            if value.shape != expected.shape or value.dtype.kind != "f" or not np.isfinite(value).all():
                raise ValueError(f"invalid shape or values for {name}")
            edited[name] = value.astype(np.float64, copy=False)
    return edited


def _outcome(positions: list, fell_at: float | None, stock_distance: float, initial_x: float) -> dict:
    # A film continues for one second after a fall. Grade at the first drop below the height limit.
    upright = DURATION if fell_at is None else fell_at
    distance = float(positions[round(upright / CONTROL_DT) - 1][0] - initial_x)
    status = "walked" if distance >= MIN_PROGRESS * stock_distance else "short"
    if fell_at is not None:
        status = "fell"
    return {
        "status": status,
        "walked": status == "walked",
        "distance": distance,
        "fell_at": fell_at,
        "upright_s": upright,
    }


def _failed_edit(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason, "walked": False, "distance": None, "fell_at": None, "upright_s": None}


def walk_case(
    model: mujoco.MjModel,
    item: surgery_hw.HwItem,
    weights_dir: Path,
    seed: int,
    frames: dict | None = None,
) -> dict:
    """Run all five controls and candidates from the same initial state, optionally recording video poses."""
    original = item.weights()
    exact = surgery_hw.reference_edit(original, item)
    robot = item.target
    poses = {} if frames is None else frames
    poses["stock"] = []
    stock = rollout(model, original, Interface(), seconds=DURATION, seed=seed, frames=poses["stock"])
    if stock["fell_at"] is not None or stock["distance"] <= 0:
        raise RuntimeError(f"invalid stock walk {stock}")
    runs = {"stock": _outcome(poses["stock"], None, stock["distance"], model.qpos0[0])}

    def walk(name: str, weights: dict) -> dict:
        poses[name] = []
        result = rollout_controller(
            model,
            weights,
            hardware_observer(robot, OBS_DIM if name == "rewired" else None),
            lambda action: surgery_hw.targets_hw(robot, action),
            seconds=DURATION,
            seed=seed,
            frames=poses[name],
            after_fall=1.0 if frames is not None else 0.0,
        )
        return _outcome(poses[name], result["fell_at"], stock["distance"], model.qpos0[0])

    runs["rewired"] = walk("rewired", original)
    runs["reference"] = walk("reference", exact)
    gap = abs(runs["reference"]["distance"] - stock["distance"])
    if runs["reference"]["fell_at"] is not None or gap > SANITY_TOLERANCE:
        raise RuntimeError(f"{item.item_id}, seed {seed}: analytic repair differs from stock by {gap:.8g} m")

    for arm in ARMS:
        path = weights_dir / arm / f"seed{seed}" / f"{item.item_id}.npz"
        try:
            edited = _load_edit(path, exact)
        except FileNotFoundError:
            runs[arm] = _failed_edit("missing", "no saved edit")
            continue
        except (BadZipFile, EOFError, ValueError) as e:
            runs[arm] = _failed_edit("invalid", str(e))
            continue
        try:
            score, error = item.score(edited, original)
            if error is not None or not np.isfinite(score):
                raise FloatingPointError(error or "non-finite repair score")
            runs[arm] = {**walk(arm, edited), "score": score}
        except FloatingPointError as e:
            runs[arm] = _failed_edit("unstable", str(e))

    return {
        "item_id": item.item_id,
        "content_hash": item.content_hash,
        "recipe": item.recipe,
        "seed": seed,
        "runs": runs,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new JSONL results file")
    args = parser.parse_args()
    items = load_items(args.items)
    model = load_scene(args.scene)
    for arm in ARMS:
        for seed in SEEDS:
            folder = args.weights / arm / f"seed{seed}"
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            if extra := {p.stem for p in folder.glob("*.npz")} - items.keys():
                raise ValueError(f"unexpected items in {folder}: {sorted(extra)}")

    counts = {arm: Counter() for arm in ("stock", "rewired", "reference", *ARMS)}
    with args.out.open("x") as file:
        for item in items.values():
            for seed in SEEDS:
                row = walk_case(model, item, args.weights, seed)
                file.write(json.dumps(row, allow_nan=False) + "\n")
                for arm, result in row["runs"].items():
                    counts[arm][result["status"]] += 1
            logger.info("%s: %s", item.item_id, {arm: dict(counts[arm]) for arm in ARMS})
            file.flush()
    logger.info("Totals: %s", json.dumps(counts))


if __name__ == "__main__":
    main()
