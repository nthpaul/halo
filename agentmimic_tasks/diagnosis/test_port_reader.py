"""The decoder sees a pair of controllers and the exact buffers a policy saw."""

import numpy as np
import pytest
from port_reader import diagnose, recover, signals_only
from response_model import Dynamics


def pair():
    rng = np.random.default_rng(1964)
    old = {
        "lstm.weight_ih_l0": rng.normal(size=(91, 47)),
        "lstm.bias_ih_l0": rng.normal(size=91),
        "lstm.bias_hh_l0": rng.normal(size=91),
        "actor.2.weight": rng.normal(size=(12, 21)),
        "actor.2.bias": rng.normal(size=12),
    }
    transform = rng.normal(size=(47, 50))
    offset = rng.normal(size=47)
    action = np.eye(12)[rng.permutation(12)]
    action[:2] = np.array([[1, 1], [1, -1]]) @ action[:2]
    action_offset = rng.normal(size=12)
    new = dict(old)
    new["lstm.weight_ih_l0"] = old["lstm.weight_ih_l0"] @ transform
    delta = old["lstm.weight_ih_l0"] @ offset
    for key in ("lstm.bias_ih_l0", "lstm.bias_hh_l0"):
        new[key] = old[key] + delta / 2
    new["actor.2.weight"] = action @ old["actor.2.weight"]
    new["actor.2.bias"] = action @ old["actor.2.bias"] + action_offset
    return old, new, (transform, offset, action, action_offset)


def test_decode_both_layers_with_linked_axes_and_offsets():
    old, new, (t, c, a, e) = pair()
    rng = np.random.default_rng(24)
    x, u = rng.normal(size=(15, 50)), rng.normal(size=(15, 12))
    expected = x @ t.T + c
    m = recover(old, new)
    q, v, command = m.physical(x, u @ a.T + e)
    np.testing.assert_allclose(q, expected[:, 9:21], atol=1e-10)
    np.testing.assert_allclose(v, expected[:, 21:33] / 0.05, atol=1e-10)
    np.testing.assert_allclose(command, u * 0.25, atol=1e-10)


@pytest.mark.parametrize("matrix", ["lstm.weight_ih_l0", "actor.2.weight"])
def test_do_not_guess_invisible_coordinates(matrix):
    old, new, _ = pair()
    old[matrix][:] = 0
    with pytest.raises(ValueError, match="rank"):
        recover(old, new)


def recording(fault):
    # Coupled drive. Raw velocity and position occupy two separated blocks.
    rng = np.random.default_rng(1122)
    old, _, (_, _, a, _) = pair()
    t = np.zeros((47, 51))
    t[9:21, 33:45] = np.linalg.inv(a) / 20
    t[21:33, 7:19] = np.linalg.inv(a) * 0.05 / 6
    new = dict(old)
    new["lstm.weight_ih_l0"] = old["lstm.weight_ih_l0"] @ t
    new["actor.2.weight"] = a @ old["actor.2.weight"]
    new["actor.2.bias"] = a @ old["actor.2.bias"]
    w = np.vstack([np.eye(12) * 4, np.eye(12) * 0.3, np.zeros((1, 12))])
    model = Dynamics(w, 100 * np.eye(12), np.ones(12) * 0.1)
    u = rng.normal(size=(150, 12))
    q = np.zeros_like(u)
    v = np.zeros_like(u)
    for i in range(len(q) - 1):
        command = u[i].copy()
        if fault == "motor 0":
            command[0] *= -1
        v[i + 1] = 4 * (0.25 * np.linalg.solve(a, command) - q[i]) + 0.3 * v[i]
        q[i + 1] = q[i] + (v[i + 1] + v[i]) / 100
    x = rng.normal(size=(len(q), 51))
    x[:, 33:45] = q @ a.T * 20
    x[:, 7:19] = v @ a.T * 6
    if fault == "sensor 8":
        x[:, 8] *= -1
    return model, old, new, x, u


@pytest.mark.parametrize("fault", ["healthy", "motor 0", "sensor 8"])
def test_recover_raw_addresses_even_for_coupled_outputs(fault):
    model, old, new, x, u = recording(fault)
    first = x.copy(), u.copy()
    assert diagnose(recover(old, new), model, x, u) == fault
    assert signals_only(x, u) == fault
    np.testing.assert_array_equal(x, first[0])
    np.testing.assert_array_equal(u, first[1])


def test_hidden_wrong_edit_can_have_full_rank():
    model, old, new, x, u = recording("healthy")
    wrong = dict(new)
    wrong["actor.2.weight"] = new["actor.2.weight"].copy()
    wrong["actor.2.weight"][0] *= -1
    wrong["actor.2.bias"] = new["actor.2.bias"].copy()
    wrong["actor.2.bias"][0] *= -1
    assert diagnose(recover(old, wrong), model, x, u) == "motor 0"


def test_short_and_still_recordings_supply_no_basis_for_a_repair():
    model, old, new, x, u = recording("healthy")
    for steps in (1, 10):
        assert signals_only(x[:steps] * 0, u[:steps] * 0) == "healthy"
        assert diagnose(recover(old, new), model, x[:steps] * 0, u[:steps] * 0) == "healthy"


def test_signal_baseline_can_abstain_on_motor_evidence_only():
    for fault, reply in (("motor 0", "healthy"), ("sensor 8", "sensor 8")):
        _, _, _, x, u = recording(fault)
        assert signals_only(x, u, minimum=1.0) == reply
    with pytest.raises(ValueError, match="threshold"):
        signals_only(x, u, minimum=1.1)
