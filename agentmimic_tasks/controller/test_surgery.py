"""The reference edit makes the G1 policy act identically on a changed robot; the unedited policy does not."""

from pathlib import Path

import numpy as np
import pytest
from g1_interface import DEFAULT, Interface, observe, targets
from g1_policy import ACT_DIM, forward, initial_state
from surgery import random_interface, reference_edit

WEIGHTS = dict(np.load(Path(__file__).parent / "g1_policy_weights.npz"))


def _max_target_gap(src: Interface, src_w: dict, tgt: Interface, tgt_w: dict, seed: int) -> float:
    """Drive both policies through one random physical trajectory; max gap between their physical joint targets."""
    rng = np.random.default_rng(seed)
    s_state, t_state = initial_state(src_w), initial_state(tgt_w)
    s_act, t_act = np.zeros(ACT_DIM), np.zeros(ACT_DIM)
    worst = 0.0
    for step in range(60):
        q, dq = DEFAULT + rng.normal(0, 0.3, ACT_DIM), rng.normal(0, 3.0, ACT_DIM)
        quat = rng.normal(0, 1, 4)
        quat /= np.linalg.norm(quat)
        omega = rng.normal(0, 1, 3)
        t = step * 0.02
        s_out, s_state = forward(src_w, observe(src, q, dq, quat, omega, s_act, t)[None], s_state)
        t_out, t_state = forward(tgt_w, observe(tgt, q, dq, quat, omega, t_act, t)[None], t_state)
        s_act, t_act = s_out[0], t_out[0]
        worst = max(worst, float(np.abs(targets(src, s_act) - targets(tgt, t_act)).max()))
    return worst


@pytest.mark.parametrize("seed", range(8))
def test_reference_edit_is_exact(seed):
    tgt = random_interface(np.random.default_rng(seed))
    edited = reference_edit(WEIGHTS, Interface(), tgt)
    assert _max_target_gap(Interface(), WEIGHTS, tgt, edited, seed) < 1e-9


@pytest.mark.parametrize("seed", range(8))
def test_unedited_policy_diverges(seed):
    tgt = random_interface(np.random.default_rng(seed))
    assert _max_target_gap(Interface(), WEIGHTS, tgt, WEIGHTS, seed) > 0.1


def test_edit_between_two_changed_robots():
    rng = np.random.default_rng(99)
    a, b = random_interface(rng), random_interface(rng)
    w_a = reference_edit(WEIGHTS, Interface(), a)
    assert _max_target_gap(a, w_a, b, reference_edit(w_a, a, b), 99) < 1e-9


def test_edit_keeps_every_shape():
    edited = reference_edit(WEIGHTS, Interface(), random_interface(np.random.default_rng(0)))
    assert {k: v.shape for k, v in edited.items()} == {k: v.shape for k, v in WEIGHTS.items()}
