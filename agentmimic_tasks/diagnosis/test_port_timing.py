"""A delayed correction keeps the original start, push and the full decision prefix."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
import port_timing as timing  # noqa: E402


@pytest.fixture
def first():
    return {
        "archive": "a" * 64,
        "steps": 35,
        "trace": timing.study.trace_hash(np.ones((35, 4)), np.ones((35, 12))),
        "first": {"distance": 0.15, "fell_at": 0.70, "push_ticks": 5},
        "calls": {
            "200ms": {"signals": "healthy", "weights": "motor 5"},
            "500ms": {"signals": "motor 5", "weights": "motor 5"},
            "end": {"signals": "sensor 10", "weights": "sensor 10"},
        },
    }


CASE = {"start": 32, "restart": 50, "fault": "motor 5", "push": -0.4}


def dummy(monkeypatch, corrupt=None):
    calls = []

    def walk(scene, weights, robot, seed, fault, fix="healthy", push=0, *, after=0):
        calls.append((seed, fault, push, after, fix))
        n = 250 if after else 35
        run = {"distance": 2.1 if after else 0.15, "fell_at": None if after else 0.70, "push_ticks": 5}
        x, u = np.ones((n, 4)), np.ones((n, 12))
        if after:
            x[after:] *= -1
            u[after:] *= -1
        if corrupt == "baseline" and not after:
            x[-1] *= -1
        if corrupt == "prefix" and after == 25:
            u[24] *= -1
        return run, x, u

    monkeypatch.setattr(timing.study.port_walk, "record", walk)
    return calls


def test_only_distinct_interventions_are_replayed_without_reset(monkeypatch, first):
    calls = dummy(monkeypatch)
    results = timing.continue_walk(None, {}, None, CASE, first)
    assert calls == [
        (32, "motor 5", -0.4, 0, "healthy"),
        (32, "motor 5", -0.4, 10, "motor 5"),
        (32, "motor 5", -0.4, 25, "motor 5"),
    ]
    assert results["200ms"]["signals"]["fell_at"] == 0.70
    assert results["200ms"]["weights"]["fell_at"] is None
    assert results["500ms"]["weights"] == results["500ms"]["signals"]
    first["calls"]["500ms"] = {"weights": "invalid", "signals": "healthy"}
    assert timing.continue_walk(None, {}, None, CASE, first)["500ms"]["weights"]["fell_at"] == 0.70


@pytest.mark.parametrize("issue", ["baseline", "prefix"])
def test_reject_changed_start_or_early_command(monkeypatch, first, issue):
    dummy(monkeypatch, issue)
    with pytest.raises(ValueError, match=issue):
        timing.continue_walk(None, {}, None, CASE, first)
