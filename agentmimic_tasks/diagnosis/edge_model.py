"""Identify a single motor reversal from the speed change across a 50 Hz policy update.

Each record contains 12 joint speeds two milliseconds before, at and two milliseconds after
the new command, then the requested joint offsets in radians. This needs a faster speed
sensor than response_model.py. Nothing from the next control tick enters the record.
"""

from dataclasses import dataclass

import numpy as np
from response_model import DRIFT


@dataclass(frozen=True)
class Response:
    weights: np.ndarray
    bias: np.ndarray
    precision: np.ndarray


def fit(walks: list[np.ndarray], noise: float = 0.0) -> Response:
    """Regress the second difference of speed on the change in command. Each walk starts at zero offset."""
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("need a nonnegative velocity noise standard deviation")
    if not walks or any(
        t.ndim != 3 or t.shape[1:] != (4, 12) or len(t) < 1 or not np.isfinite(t).all() for t in walks
    ):
        raise ValueError("expected healthy recordings of speeds and commanded offsets")
    changes = np.concatenate([np.diff(t[:, 3], axis=0, prepend=np.zeros((1, 12))) for t in walks])
    x = np.column_stack((changes, np.ones(len(changes))))
    before, at, after, _ = np.concatenate(walks).transpose(1, 0, 2)
    y = (after - at) - (at - before)
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    # The coefficients of independent read noise are 1, -2 and 1.
    covariance = np.cov((y - x @ coefficients).T) + 6 * noise**2 * np.eye(12)
    if rank != 13 or np.linalg.matrix_rank(covariance) != 12:
        raise ValueError("insufficient independent motion in calibration")
    return Response(coefficients[:12], coefficients[12], np.linalg.inv(covariance))


class EdgeMonitor:
    """Accumulate evidence for a reversal that starts now, or persists from a previous command."""

    def __init__(self, model: Response, threshold: float = 24.0):
        self.model = model
        self.threshold = threshold
        self.command = np.zeros(12)
        self.scores = np.zeros(12)
        self.called = False

    def observe(self, sample: np.ndarray) -> int | None:
        if self.called:
            raise RuntimeError("already issued a diagnosis")
        if sample.shape != (4, 12) or not np.isfinite(sample).all():
            raise ValueError("expected three finite speed readings and commanded offsets")
        before, at, after, command = sample
        change = command - self.command
        self.command = command.copy()
        model = self.model
        residual = (after - at) - (at - before) - change @ model.weights - model.bias
        normal = np.log1p(residual @ model.precision @ residual)

        def gain(offset):
            shifted = residual + 2 * offset[:, None] * model.weights
            cost = np.sum((shifted @ model.precision) * shifted, axis=1)
            return 6.5 * (normal - np.log1p(cost))

        # At onset the old command was correct. Later, both sides of the command change are reversed.
        self.scores = np.maximum(0.0, np.maximum(gain(command), self.scores + gain(change)) - DRIFT)
        if not np.isfinite(self.scores).all():
            raise ValueError("invalid evidence")
        joint = int(np.argmax(self.scores))
        if self.scores[joint] >= self.threshold:
            self.called = True
            return joint
        return None
