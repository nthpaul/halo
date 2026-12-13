"""The detector sees command offsets and joint speeds. Decisions must be causal and pick the changed channel."""

import numpy as np
import pytest
from edge_model import EdgeMonitor, fit


def sample(u, dv):
    v = np.arange(12) / 2
    return np.stack((v - 0.1, v, v + 0.1 + dv, u))


def traces(seed=5):
    rng = np.random.default_rng(seed)
    clips = []
    for _ in range(4):
        before = np.zeros(12)
        clip = []
        for _ in range(80):
            u = rng.normal(0, 0.2, size=12)
            dv = 0.3 * (u - before) + rng.normal(0, 0.001, 12)
            clip.append(sample(u, dv))
            before = u
        clips.append(np.array(clip))
    return clips


def test_training_accounts_for_resets_and_sensor_noise():
    clips = traces()
    plain, noisy = fit(clips), fit(clips, noise=0.01)
    np.testing.assert_allclose(plain.weights, np.eye(12) * 0.3, atol=0.001)
    delta = np.linalg.inv(noisy.precision) - np.linalg.inv(plain.precision)
    np.testing.assert_allclose(delta, np.eye(12) * 0.0006, atol=1e-13)


def test_normal_motion_stays_silent_and_inputs_are_not_retained():
    detector = EdgeMonitor(fit(traces()))
    for row in traces(8)[0]:
        assert detector.observe(row) is None
        row.fill(np.nan)


@pytest.mark.parametrize("index", range(12))
def test_recognizes_a_single_motor_among_changing_commands(index):
    detector = EdgeMonitor(fit(traces()))
    rng = np.random.default_rng(800 + index)
    prev = np.zeros(12)
    diagnosis = None
    for tick in range(1, 10):
        requested = rng.uniform(0.1, 0.3, 12)
        applied = requested.copy()
        if tick >= 4:
            applied[index] *= -1
        diagnosis = detector.observe(sample(requested, 0.3 * (applied - prev)))
        prev = applied
        if diagnosis is not None:
            break
    assert diagnosis == index and 4 <= tick < 10
    with pytest.raises(RuntimeError):
        detector.observe(sample(prev, prev))


def test_invalid_input_fails_closed():
    with pytest.raises(ValueError):
        fit([np.zeros((20, 4, 12))])
    with pytest.raises(ValueError):
        fit(traces(), noise=-0.1)
    with pytest.raises(ValueError):
        fit(traces(), noise=float("nan"))
    d = EdgeMonitor(fit(traces()))
    with pytest.raises(ValueError):
        d.observe(np.zeros((3, 12)))
    with pytest.raises(ValueError):
        d.observe(np.full((4, 12), np.nan))
