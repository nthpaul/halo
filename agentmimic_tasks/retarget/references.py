"""Reference maps for an item: identity by name or position, a least-squares linear fit, and a per-pose IK bound.

The IK bound solves each pose separately (projected Levenberg-Marquardt over finite differences, several starts), so
it is an offline ceiling, not an answer a model could write. Run as a CLI to print the reference table.
"""

import argparse
import logging
import time

import numpy as np
from items import Item, generate
from kinematics import Chain, link_deltas, rotation_vector
from score import TAU, call_map, link_errors, pose_scores, sample_poses, score_angles, score_outputs

logger = logging.getLogger(__name__)

IK_ITERATIONS = 60
IK_RANDOM_STARTS = 4
FIT_POSES = 512


def _short_name(name: str) -> str:
    return name.removeprefix("left_").removesuffix("_joint").removesuffix("_link")


def identity_index(item: Item) -> list[int | None]:
    """For each target joint, the source joint with the same short name, else the one at the same position."""
    src = [_short_name(n) for n in item.source.joint_names]
    pick: list[int | None] = []
    for i, name in enumerate(item.target.joint_names):
        short = _short_name(name)
        pick.append(src.index(short) if short in src else (i if i < len(src) else None))
    return pick


def identity_angles(item: Item, q_src: np.ndarray) -> np.ndarray:
    cols = [q_src[:, k] if k is not None else np.zeros(len(q_src)) for k in identity_index(item)]
    return np.stack(cols, axis=1)


def _residual(chain: Chain, q: np.ndarray, want: np.ndarray, robust: bool) -> np.ndarray:
    """Per-link rotation-vector errors (N, 9). Robust rescales each so its squared norm is the link's score loss."""
    vec = rotation_vector(link_deltas(chain, q) @ np.swapaxes(want, -1, -2))
    if robust:
        err = np.sqrt((vec**2).sum(-1, keepdims=True) + 1e-6)
        vec = vec * np.sqrt(1 - np.exp(-err / TAU)) / err
    return vec.reshape(len(q), -1)


def _levenberg_marquardt(chain: Chain, q: np.ndarray, want: np.ndarray, robust: bool) -> np.ndarray:
    """Batched projected Levenberg-Marquardt with a forward-difference Jacobian, one damping value per pose."""
    lo, hi = chain.lower, chain.upper
    n, d = q.shape
    eye = np.eye(d)
    r = _residual(chain, q, want, robust)
    cost = (r**2).sum(1)
    lam = np.full(n, 1e-3)
    for _ in range(IK_ITERATIONS):
        jac = np.stack([(_residual(chain, q + 1e-6 * eye[k], want, robust) - r) / 1e-6 for k in range(d)], axis=-1)
        jtj = np.swapaxes(jac, 1, 2) @ jac
        grad = np.einsum("nrk,nr->nk", jac, r)
        step = np.linalg.solve(jtj + lam[:, None, None] * eye, -grad[..., None])[..., 0]
        q_new = np.clip(q + step, lo, hi)
        r_new = _residual(chain, q_new, want, robust)
        cost_new = (r_new**2).sum(1)
        better = cost_new < cost
        q = np.where(better[:, None], q_new, q)
        r = np.where(better[:, None], r_new, r)
        cost = np.where(better, cost_new, cost)
        lam = np.where(better, lam * 0.3, lam * 10).clip(1e-9, 1e6)
    return q


def solve_ik(item: Item, q_src: np.ndarray, seed: int = 0, extra_starts: tuple[np.ndarray, ...] = ()) -> np.ndarray:
    """Per-pose target angles (N, ndof_target) within limits that best match the source's link rotations."""
    chain = item.target
    lo, hi = chain.lower, chain.upper
    want = link_deltas(item.source, q_src)
    n, d = len(q_src), len(lo)
    rng = np.random.default_rng(seed)
    starts = [identity_angles(item, q_src), np.broadcast_to(chain.rest, (n, d))]
    starts += [rng.uniform(lo, hi, (n, d)) for _ in range(IK_RANDOM_STARTS)] + list(extra_starts)
    candidates = []
    for start in starts:
        q = np.clip(start, lo, hi)
        smooth = _levenberg_marquardt(chain, q, want, robust=False)
        candidates += [q, smooth, _levenberg_marquardt(chain, smooth, want, robust=True)]
    # Pick by the score itself; among near-ties take the candidate closest to the identity map, which keeps fitted
    # labels on one branch.
    stacked = np.stack(candidates)
    scores = np.stack([pose_scores(link_errors(item, q_src, c)) for c in candidates])
    dist = np.linalg.norm(stacked - starts[0], axis=-1)
    dist[scores < scores.max(0) - 1e-4] = np.inf
    return stacked[dist.argmin(0), np.arange(n)]


def fit_least_squares(item: Item, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Linear map q_tgt = A q_src + b fitted by lstsq to IK solutions on poses drawn with a separate seed."""
    q_src = sample_poses(item, FIT_POSES, seed=10_000 + seed)
    q_tgt = solve_ik(item, q_src, seed)
    design = np.hstack([q_src, np.ones((len(q_src), 1))])
    coef, *_ = np.linalg.lstsq(design, q_tgt, rcond=None)
    return coef[:-1].T, coef[-1]


def linear_map_code(item: Item, a: np.ndarray, b: np.ndarray) -> str:
    """A completion whose python block applies q_tgt = A q_src + b."""
    rows = ",\n    ".join("[" + ", ".join(f"{v:.6f}" for v in row) + "]" for row in a)
    return (
        "Linear fit.\n```python\nimport numpy as np\n\n"
        f"SRC = {item.source.joint_names!r}\nTGT = {item.target.joint_names!r}\n"
        f"A = np.array([\n    {rows},\n])\nB = np.array({[round(float(v), 6) for v in b]!r})\n\n\n"
        "def retarget(q_src):\n"
        "    q = A @ np.array([q_src[n] for n in SRC]) + B\n"
        "    return {n: float(v) for n, v in zip(TGT, q)}\n```\n"
    )


def identity_code(item: Item) -> str:
    """A completion whose python block copies angles by name, else by position, else 0."""
    src = item.source.joint_names
    pairs = ", ".join(
        f"{t!r}: {src[k]!r}" if k is not None else f"{t!r}: None"
        for t, k in zip(item.target.joint_names, identity_index(item), strict=True)
    )
    return (
        "```python\n"
        f"PICK = {{{pairs}}}\n\n\n"
        "def retarget(q_src):\n"
        "    return {t: (q_src[s] if s else 0.0) for t, s in PICK.items()}\n```\n"
    )


def reference_scores(item: Item, n_poses: int = 256, seed: int = 0) -> dict[str, float]:
    q_src = sample_poses(item, n_poses, seed)
    a, b = fit_least_squares(item)
    names = item.target.joint_names
    least_squares = call_map(lambda q: dict(zip(names, a @ list(q.values()) + b, strict=True)), item, q_src)
    return {
        "identity": score_angles(item, q_src, identity_angles(item, q_src)),
        "least_squares": score_outputs(item, q_src, least_squares).score,
        "upper_bound": score_angles(item, q_src, solve_ik(item, q_src, extra_starts=(q_src @ a.T + b,))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []
    for item in generate(args.seed, args.n):
        start = time.perf_counter()
        scores = reference_scores(item)
        rows.append(scores)
        logger.info(
            "%-20s %-58s %.3f  %.3f  %.3f  (%.1fs)",
            item.item_id,
            item.recipe[:58],
            *scores.values(),
            time.perf_counter() - start,
        )
    means = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
    print("mean " + "  ".join(f"{k}={v:.3f}" for k, v in means.items()))  # noqa: T201


if __name__ == "__main__":
    main()
