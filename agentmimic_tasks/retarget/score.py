"""Score a retargeting map by how closely the target's thigh, shank and foot follow the source's link orientations.

Poses, the error and the score formula are defined in SCORING below, which the prompt also quotes.
"""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from items import Item
from kinematics import link_deltas, rotation_angle

logger = logging.getLogger(__name__)

POSE_STD_FRACTION = 0.25
POSE_STD_CAP = 0.5
TAU = 0.15
SCORING = f"""\
Poses: each source joint is drawn from Normal(rest, s) with s = min({POSE_STD_FRACTION} * range width, \
{POSE_STD_CAP} rad), redrawn (up to 8 times) while outside its range, then clipped to the range.
Per pose: target angles are clipped to the target ranges; for each link L in (thigh, shank, foot), e_L is the \
geodesic angle between the source's and the target's R_L(q) R_L(rest)^T.
Score: mean over poses and links of exp(-e_L / {TAU}), in [0, 1].
A pose where retarget raises or returns a non-finite value scores 0. A non-dict return, a missing or extra key, or a \
non-numeric value on any pose scores 0 for the whole answer."""


@dataclass(frozen=True)
class ScoreResult:
    score: float
    error: str | None = None


def sample_poses(item: Item, n: int, seed: int = 0) -> np.ndarray:
    """Source poses (n, ndof) around rest inside the source's joint limits; the stream depends on seed and item."""
    chain = item.source
    rng = np.random.default_rng([seed, int(item.content_hash[:8], 16)])
    lo, hi, rest = chain.lower, chain.upper, chain.rest
    std = np.minimum(POSE_STD_FRACTION * (hi - lo), POSE_STD_CAP)
    q = rest + std * rng.standard_normal((n, len(rest)))
    for _ in range(8):
        bad = (q < lo) | (q > hi)
        if not bad.any():
            break
        q = np.where(bad, rest + std * rng.standard_normal(q.shape), q)
    return np.clip(q, lo, hi)


def link_errors(item: Item, q_src: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """Geodesic error (N, 3) per pose and compared link, after clipping q_tgt to the target's limits."""
    q_tgt = np.clip(q_tgt, item.target.lower, item.target.upper)
    src = link_deltas(item.source, q_src)
    tgt = link_deltas(item.target, q_tgt)
    return rotation_angle(tgt @ np.swapaxes(src, -1, -2))


def pose_scores(errors: np.ndarray) -> np.ndarray:
    return np.exp(-errors / TAU).mean(axis=-1)


def score_outputs(item: Item, q_src: np.ndarray, outputs: list) -> ScoreResult:
    """Score one retarget output per source pose. An output is the returned dict, or a str naming the exception."""
    names = item.target.joint_names
    expected = set(names)
    q_tgt = np.zeros((len(outputs), len(names)))
    ok = np.ones(len(outputs), dtype=bool)
    first_pose_error = None
    for i, out in enumerate(outputs):
        if isinstance(out, str):
            ok[i] = False
            first_pose_error = first_pose_error or f"pose {i}: {out}"
            continue
        if not isinstance(out, dict):
            return ScoreResult(0.0, f"retarget returned {type(out).__name__}, not dict")
        if set(out) != expected:
            missing, extra = sorted(expected - set(out)), sorted(set(out) - expected, key=str)
            return ScoreResult(0.0, f"wrong keys: missing {missing}, extra {extra}")
        for k, name in enumerate(names):
            value = out[name]
            if isinstance(value, bool) or not isinstance(value, int | float | np.number):
                return ScoreResult(0.0, f"value for {name!r} is {type(value).__name__}, not a number")
            q_tgt[i, k] = float(value)
        if not np.isfinite(q_tgt[i]).all():
            ok[i] = False
            first_pose_error = first_pose_error or f"pose {i}: non-finite value"
    scores = np.zeros(len(outputs))
    if ok.any():
        scores[ok] = pose_scores(link_errors(item, q_src[ok], q_tgt[ok]))
    error = None if ok.all() else f"{(~ok).sum()} of {len(ok)} poses failed; first: {first_pose_error}"
    return ScoreResult(float(scores.mean()), error)


def call_map(fn: Callable[[dict], dict], item: Item, q_src: np.ndarray) -> list:
    names = item.source.joint_names
    outputs = []
    for row in q_src:
        try:
            outputs.append(fn({name: float(v) for name, v in zip(names, row, strict=True)}))
        except Exception as exc:
            outputs.append(f"{type(exc).__name__}: {exc}")
    return outputs


def score_map(fn: Callable[[dict], dict], item: Item, n_poses: int = 256, seed: int = 0) -> float:
    """Score in [0, 1] of the map `fn` on `item`; see SCORING."""
    q_src = sample_poses(item, n_poses, seed)
    return score_outputs(item, q_src, call_map(fn, item, q_src)).score


def score_angles(item: Item, q_src: np.ndarray, q_tgt: np.ndarray) -> float:
    """Score of target angles already in hand, (N, ndof_target) for poses q_src."""
    return float(pose_scores(link_errors(item, q_src, q_tgt)).mean()) if len(q_src) else math.nan
