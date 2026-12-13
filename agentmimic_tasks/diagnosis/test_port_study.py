"""Assignment, recorder access, decision freeze and shared starts for the offline fault test."""

import json
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("mujoco")
import port_study as study  # noqa: E402
from port_walk import hw  # noqa: E402


@pytest.fixture(scope="module")
def development():
    return [r for r in hw.generate(32101, 800) if r.network == "g1"][:60]


def test_port_assignment_balances_and_pairs_all_interventions(development):
    plan = study.schedule(development)
    assert len(plan) == 1080 and plan == study.schedule(development)
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan
    assert len({r["start"] for r in plan} | {r["restart"] for r in plan}) == 360
    for sample in (0, 1, 2):
        group = [r for r in plan if r["sample"] == sample]
        assert Counter(r["port"] for r in group) == dict.fromkeys(range(12), 30)
        assert Counter(r["push"] for r in group) == {0: 180, -0.4: 90, 0.4: 90}
        for item, j in zip(development, range(0, 360, 6), strict=True):
            rows = group[j : j + 6]
            for k in ("item_id", "start", "restart", "sample", "port", "coupled"):
                assert len({r[k] for r in rows}) == 1
            port = rows[0]["port"]
            sensor = item.target.slices()["motor_vel"].start + port
            assert rows[0]["item_id"] == item.item_id
            assert [r["fault"] for r in rows] == [f"motor {port}", f"sensor {sensor}", "healthy"] * 2
            assert rows[0]["coupled"] == (np.count_nonzero(item.target.coupling[port]) == 2)
    with pytest.raises(ValueError):
        study.schedule(development[:-1] + development[:1])


def test_distinct_input_streams_and_200_ms_cutoff(monkeypatch):
    observed = []

    def fake_diagnosis(coords, dynamics, x, u):
        assert len(x) == len(u) and x[-1, 0] == len(x) - 1
        observed.append((coords, len(x)))
        return "sensor 0" if coords == "manual" else "healthy"

    def fake_control(x, u, *, minimum):
        assert {10: 0.9, 25: 0.4, 52: 0.2}[len(x)] == minimum
        return "motor 7"

    monkeypatch.setattr(study.reader, "diagnose", fake_diagnosis)
    monkeypatch.setattr(study.reader, "signals_only", fake_control)
    calls = study.verdicts("decoded", "manual", None, np.arange(52)[:, None], np.ones((52, 12)))
    assert set(calls) == {"200ms", "500ms", "end"}
    assert all(
        c == {"weights": "healthy", "manual": "sensor 0", "signals": "motor 7", "fallback": "motor 7"}
        for c in calls.values()
    )
    assert sorted(observed) == [(k, n) for k in ("decoded", "manual") for n in (10, 25, 52)]


def test_short_recording_and_unrecoverable_edit_keep_manual_control(monkeypatch):
    monkeypatch.setattr(study.reader, "diagnose", lambda _, _model, x, _u: f"motor {len(x)}")
    monkeypatch.setattr(study.reader, "signals_only", lambda *a, **k: "sensor 21")
    calls = study.verdicts(None, "manual", None, np.ones((7, 50)), np.ones((7, 12)))
    assert calls["end"] == calls["200ms"] == calls["500ms"]
    assert calls["end"] == {"weights": "invalid", "manual": "motor 7", "signals": "sensor 21", "fallback": "invalid"}


def test_reset_only_uses_full_decisions_and_changes_start(monkeypatch):
    asks = []

    def replay(_scene, _weights, _target, seed, fault, fix="healthy", push=0, frames=None):
        asks.append((seed, fault, fix, push))
        return {"distance": 2.4, "fell_at": None, "push_ticks": 0}, None, None

    monkeypatch.setattr(study.port_walk, "record", replay)
    case = {"restart": 667, "start": 654, "fault": "motor 2", "push": 0.4}
    first = {
        "calls": {
            "200ms": {"manual": "motor 5"},
            "end": {"weights": "sensor 15", "signals": "invalid", "manual": "motor 2", "fallback": "sensor 15"},
        }
    }
    result = study.replay_fixes(None, None, None, case, first)
    assert set(result) == {"healthy", "motor 2", "sensor 15"}
    assert sorted(asks) == [(667, "motor 2", fix, 0) for fix in sorted(result)]


def test_trace_hash_binds_both_buffers_and_order():
    x = np.zeros((20, 50))
    actions = np.ones((20, 12))
    first = study.trace_hash(x, actions)
    assert first == study.trace_hash(x.copy(order="F"), actions)
    assert first != study.trace_hash(x + 1, actions)
    assert first != study.trace_hash(x, actions + 1)
    assert first != study.trace_hash(actions, x)
