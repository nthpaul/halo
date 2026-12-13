"""Diagnose one persistent raw port reversal after a recorded walk, without the new manual.

The controller pair supplies a coordinate change, not the diagnosis. Both readers use the
policy's actual input buffers and pre-fault outgoing requests. No simulator import here.
"""

from dataclasses import dataclass

import numpy as np
from diagnose import HEALTHY
from response_model import DRIFT, LIMITS, RATE_HZ, Dynamics

N = 12
POSITION = slice(9, 21)
VELOCITY = slice(21, 33)
SPEED_GAIN = 0.05
ACTION_GAIN = 0.25


@dataclass(frozen=True)
class Coordinates:
    """The original controller consumes T x + c. Its last layer is changed from a to A a + e."""

    t: np.ndarray
    c: np.ndarray
    a: np.ndarray
    e: np.ndarray

    def physical(self, x, requests):
        offsets = x @ self.t[POSITION].T + self.c[POSITION]
        speeds = (x @ self.t[VELOCITY].T + self.c[VELOCITY]) / SPEED_GAIN
        desired = np.linalg.solve(self.a, (requests - self.e).T).T * ACTION_GAIN
        return offsets, speeds, desired


def _solve(w, target):
    coefficients, _, rank, _ = np.linalg.lstsq(w, target, rcond=None)
    if rank < w.shape[1]:
        raise ValueError("stock controller lacks full rank")
    return coefficients


def recover(original, edited):
    """Recover the least-squares maps assuming the hidden representation is unchanged."""
    shift = sum(edited[k] - original[k] for k in ("lstm.bias_ih_l0", "lstm.bias_hh_l0"))
    inputs = "lstm.weight_ih_l0"
    outputs = "actor.2.weight"
    observation = _solve(original[inputs], np.column_stack([edited[inputs], shift]))
    action = _solve(original[outputs].T, edited[outputs].T).T
    if np.linalg.matrix_rank(action) < N:
        raise ValueError("rank-deficient action map")
    bias = edited["actor.2.bias"] - action @ original["actor.2.bias"]
    return Coordinates(observation[:, :-1], observation[:, -1], action, bias)


def _gains(mapping: Coordinates, dynamics: Dynamics, x, requests):
    """Return per-transition gains in fit for all 12 velocity and all 12 motor hypotheses."""
    q, v, u = mapping.physical(x, requests)

    # Project joint kinematics onto each drive. A row can span both ankle axes.
    directions = mapping.a / np.linalg.norm(mapping.a, axis=1)[:, None]
    position_rate = RATE_HZ * np.diff(q, axis=0) @ directions.T
    velocity = ((v[1:] + v[:-1]) / 2) @ directions.T
    scale = np.linalg.norm(directions * dynamics.rate_scale, axis=1)
    ordinary = (position_rate - velocity) / scale
    flipped = (position_rate + velocity) / scale
    sensor = np.log1p(ordinary**2) - np.log1p(flipped**2)

    features = np.column_stack([u[:-1] - q[:-1], v[:-1], np.ones(len(u) - 1)])
    residual = v[1:] - features @ dynamics.weights
    # Negating request i changes a full vector of physical offsets by −2 u_i A⁻¹[:,i] × 0.25.
    effects = ACTION_GAIN * np.linalg.solve(mapping.a.T, dynamics.weights[:N])
    alternatives = residual[:, None, :] + 2 * requests[:-1, :, None] * effects[None, :, :]
    normal_cost = np.sum((residual @ dynamics.precision) * residual, axis=1)
    costs = np.sum((alternatives @ dynamics.precision) * alternatives, axis=2)
    motor = (N + 1) / 2 * (np.log1p(normal_cost[:, None]) - np.log1p(costs))
    return sensor, motor


def diagnose(mapping, dynamics, x, requests):
    """Use the entire recording. Check velocity first because the motor test presumes reliable speeds."""
    sensor, motor = _gains(mapping, dynamics, x, requests)
    scores = (sensor - DRIFT).sum(axis=0)
    k = scores.argmax()
    if scores[k] >= LIMITS[N]:
        column = np.abs(mapping.a[k] @ mapping.t[VELOCITY]).argmax()
        return f"sensor {column}"
    scores = (motor - DRIFT).sum(axis=0)
    k = scores.argmax()
    return f"motor {k}" if scores[k] >= LIMITS[0] else HEALTHY


def _unit(v):
    length = np.linalg.norm(v, axis=0)
    return v / np.where(length > 0, length, 1)


def _find_blocks(x):
    """The two unknown, nonoverlapping blocks each have one column per port in port order."""
    similarities = _unit(np.diff(x, axis=0)).T @ _unit(x[1:] + x[:-1])
    # Sum absolute cosines along each possible block diagonal. A reversed speed keeps its magnitude.
    n = x.shape[1] - N + 1
    scores = sum(abs(similarities[i : i + n, i : i + n]) for i in range(N))
    available = np.abs(np.arange(n)[:, None] - np.arange(n)) >= N
    q, v = np.unravel_index(np.argmax(np.where(available, scores, -1)), scores.shape)
    return q, v, similarities.diagonal(offset=v - q)[min(q, v) : min(q, v) + N]


def signals_only(x, requests, *, minimum=0.3):
    """A control with no weights or calibration. Match position and speed by derivatives.

    Estimate the sign of a port's command effect on its next velocity after accounting for current
    position, speed and a constant. This is a partial correlation, fitted separately per port.
    """
    if not 0 <= minimum <= 1:
        raise ValueError("motor threshold must be between zero and one")
    if len(x) < 6:
        return HEALTHY
    q, v, cosine = _find_blocks(x)
    k = cosine.argmin()
    if cosine[k] < -0.5:
        return f"sensor {v + k}"
    partial = []
    for j in range(N):
        state = np.column_stack((x[:-1, q + j], x[:-1, v + j], np.ones(len(x) - 1)))
        pair = np.column_stack((requests[:-1, j], x[1:, v + j]))
        res = _unit(pair - state @ np.linalg.lstsq(state, pair, rcond=None)[0])
        partial.append(res[:, 0] @ res[:, 1])
    k = np.argmin(partial)
    return f"motor {k}" if minimum < 1 and partial[k] < -minimum else HEALTHY
