"""Learn healthy one-step motion. Compare each new measurement with 24 possible sign reversals."""

from dataclasses import dataclass

import numpy as np
from diagnose import NAMES

LABELS = tuple(f"{kind} {name}" for kind in ("motor", "sensor") for name in NAMES)
LIMITS = (24.0,) * len(NAMES) + (8.0,) * len(NAMES)
DRIFT = 0.1
RATE_HZ = 50


@dataclass(frozen=True)
class Dynamics:
    weights: np.ndarray
    precision: np.ndarray
    rate_scale: np.ndarray


def fit(traces: list[np.ndarray]) -> Dynamics:
    """Fit the next joint velocities from the command errors and current velocities within each healthy walk."""
    if not traces or any(
        t.ndim != 3 or t.shape[1:] != (3, len(NAMES)) or len(t) < 2 or not np.isfinite(t).all() for t in traces
    ):
        raise ValueError("expected healthy walks with finite positions, velocities and commanded offsets")
    q, v, u = np.concatenate([t[:-1] for t in traces]).transpose(1, 0, 2)
    next_q, next_v, _ = np.concatenate([t[1:] for t in traces]).transpose(1, 0, 2)
    x = np.column_stack([u - q, v, np.ones(len(v))])
    weights, _, rank, _ = np.linalg.lstsq(x, next_v, rcond=None)
    residual = next_v - x @ weights
    scale = np.std(RATE_HZ * (next_q - q) - (v + next_v) / 2, axis=0)
    if rank != x.shape[1] or np.any(scale <= 0) or np.linalg.matrix_rank(np.cov(residual.T)) != len(NAMES):
        raise ValueError("calibration lacks independent motion across the joints")
    return Dynamics(weights, np.linalg.inv(np.cov(residual.T)), scale)


def evidence(model: Dynamics, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Positive scores favor a reversal. The motor cost is a heavy-tailed joint prediction error."""
    q, v, u = previous
    next_q, next_v, _ = current
    residual = next_v - np.concatenate([u - q, v, [1.0]]) @ model.weights
    # Flipping a single input changes the residual by twice its contribution to the prediction.
    flipped = residual + 2 * u[:, None] * model.weights[: len(NAMES)]
    normal_error = residual @ model.precision @ residual
    flipped_errors = np.sum((flipped @ model.precision) * flipped, axis=1)
    motor = ((len(NAMES) + 1) / 2) * (np.log1p(normal_error) - np.log1p(flipped_errors))
    actual = RATE_HZ * (next_q - q)
    midpoint = (v + next_v) / 2
    normal = (actual - midpoint) / model.rate_scale
    reversed_rate = (actual + midpoint) / model.rate_scale
    sensor = np.log1p(normal**2) - np.log1p(reversed_rate**2)
    return np.concatenate([motor, sensor])


class ResponseMonitor:
    """Accumulate evidence for one fault from consecutive sensor readings. Stop on the first decision."""

    def __init__(self, model: Dynamics):
        self.model = model
        self.previous = None
        self.scores = np.zeros(len(LABELS))
        self.called = False

    def observe(self, sample: np.ndarray) -> str | None:
        if self.called:
            raise RuntimeError("already issued a diagnosis for this walk")
        if sample.shape != (3, len(NAMES)) or not np.isfinite(sample).all():
            raise ValueError("expected finite positions, velocities and commanded offsets")
        if self.previous is not None:
            update = evidence(self.model, self.previous, sample)
            self.scores = np.maximum(0, self.scores + update - DRIFT)
            ratios = self.scores / LIMITS
            index = ratios.argmax()
            if ratios[index] >= 1:
                self.called = True
                return LABELS[index]
        self.previous = sample.copy()
        return None
