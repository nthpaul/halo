"""Check the learned monitor with synthetic one-joint reversals."""

import numpy as np
import pytest
from response_model import Dynamics, ResponseMonitor, fit


def ideal():
    """Each commanded offset minus angle equals the next velocity, with unit covariance."""
    return Dynamics(np.vstack([np.eye(12), np.zeros((13, 12))]), np.eye(12), np.full(12, 0.1))


def test_fit_uses_only_adjacent_pairs_in_the_same_recording():
    rng = np.random.default_rng(4125)
    streams = [rng.normal(size=(55, 3, 12)), rng.normal(size=(75, 3, 12)) + 3]
    x, y, rates = [], [], []
    for stream in streams:
        for (q, v, u), (pos, vel, _) in zip(stream[:-1], stream[1:], strict=True):
            x.append(np.r_[u - q, v, 1])
            y.append(vel)
            rates.append(50 * (pos - q) - (v + vel) / 2)
    x = np.array(x)
    matrix = np.linalg.solve(x.T @ x, x.T @ y)
    learned = fit(streams)
    np.testing.assert_allclose(matrix, learned.weights, atol=1e-10)
    np.testing.assert_allclose(np.cov((y - x @ matrix).T) @ learned.precision, np.eye(12), atol=1e-10)
    np.testing.assert_allclose(np.std(rates, axis=0), learned.rate_scale)


def test_first_decision_uses_previous_motor_command_and_needs_accumulated_evidence():
    solver = ResponseMonitor(ideal())
    frame = np.zeros((3, 12))
    frame[2, 4] = 1
    assert solver.observe(frame) is None
    frame[1, 4] = -1
    for i in range(2):
        assert solver.observe(frame) is None
        assert solver.scores[4] == pytest.approx((i + 1) * (6.5 * np.log(5) - 0.1))
    frame[2, 4] = 0
    assert solver.observe(frame) == "motor left_ankle_pitch"
    with pytest.raises(RuntimeError):
        solver.observe(frame)


def test_sensor_reversal_and_healthy_period():
    for sign in (-1, 1):
        solver = ResponseMonitor(ideal())
        frame = np.zeros((3, 12))
        frame[1, 3] = sign
        for step in range(3):
            frame[0, 3] = frame[2, 3] = step / 50
            assert solver.observe(frame) == ("sensor left_knee" if sign == -1 and step == 2 else None)
        if sign == 1:
            assert not np.any(solver.scores)


def test_malformed_or_uninformative_calibration_cannot_be_used():
    with pytest.raises(ValueError):
        fit([np.zeros((100, 3, 12))])
    for frame in [np.zeros((3, 11)), np.full((3, 12), np.nan)]:
        with pytest.raises(ValueError):
            ResponseMonitor(ideal()).observe(frame)
