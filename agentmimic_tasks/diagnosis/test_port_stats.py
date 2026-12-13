"""Synthetic paired port records. These tests require no policy files, simulator or model."""

import json

import numpy as np
import port_stats
import pytest


def pair():
    """60 toy manuals. One installation always missing, all original-model installs missing."""
    diagnoses, restarts = [], []
    for sample in range(3):
        for i in range(60):
            port = (i + sample) % 12
            start = 60 * sample + i
            for push in (0.0, 0.4 if i % 2 else -0.4):
                for fault in (f"motor {port}", f"sensor {port + 20}", "healthy"):
                    meta = {
                        "item_id": f"x{i}",
                        "sample": sample,
                        "port": port,
                        "coupled": port < 2,
                        "push": push,
                        "start": start,
                        "restart": start + 1000,
                        "fault": fault,
                        "base": None,
                    }
                    motor = fault.startswith("motor")
                    healthy = fault == "healthy"
                    steps = 5 if motor else 23 if push and not healthy else 250
                    first = {
                        "distance": 0.1,
                        "fell_at": steps / 50 if steps < 250 else None,
                        "push_ticks": max(0, min(steps - 20, 5)) if push else 0,
                    }
                    calls = {}
                    for horizon in ("200ms", "500ms", "end"):
                        weights = "healthy" if motor and i >= 30 else fault
                        if healthy and i == 0 and horizon == "end":
                            weights = "motor 3"
                        signals = "healthy" if motor and horizon == "200ms" else fault
                        calls[horizon] = {
                            "weights": weights,
                            "signals": signals,
                            "manual": fault,
                            "fallback": signals if weights == "healthy" else weights,
                        }
                    trace = f"{start * 10 + (5 if push and steps > 20 else 0) + (0 if motor else 1 if healthy else 2):064x}"
                    diagnosis = {
                        "archive": f"{start:064x}",
                        "trace": trace,
                        "steps": steps,
                        "first": first,
                        "calls": calls,
                    }
                    fixes = {"healthy", fault, *calls["end"].values()}
                    results = {
                        fix: {
                            "distance": 9.0 if fix == fault else 8.9,
                            "fell_at": 1.0 if fix != fault and (motor or healthy) else None,
                        }
                        for fix in fixes
                    }
                    diagnoses.append({**meta, "trained": diagnosis if i != 59 else None})
                    restarts.append({**meta, "trained": results if i != 59 else None, "stock": 10.0})
    return diagnoses, restarts


def test_recount_keeps_every_attempt_and_clusters_whole_manuals(tmp_path, capsys):
    d, r = pair()
    for name, rows in [("diagnoses", d), ("restarts", r)]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    port_stats.main([str(tmp_path)])
    summary = json.loads(capsys.readouterr().out)
    primary = summary["primary"]
    group = summary["trained"]["clean"]
    assert group["n"] == primary["n"] == 540
    assert group["missing"] == 9
    assert group["diagnosis"]["200ms"]["weights"]["correct"] == 444
    assert group["diagnosis"]["200ms"]["signals"]["correct"] == 354
    assert primary["delta"] == pytest.approx(90 / 540)
    expected = np.random.default_rng(0).choice([1 / 3] * 30 + [0.0] * 30, (10000, 60)).mean(axis=1)
    np.testing.assert_allclose(primary["interval_95"], np.percentile(expected, [2.5, 97.5]))
    assert group["by_fault"]["motor"]["diagnosis"]["200ms"]["weights"]["correct"] == 90
    assert group["coupled"]["n"] == 60
    assert group["fell"]["n"] == 177
    assert summary["trained"]["pushed"]["fell"]["n"] == 354
    assert summary["base"]["clean"]["fell"]["n"] == 0
    assert summary["base"]["clean"]["diagnosis"]["end"]["signals"]["correct"] == 0
    assert summary["base"]["clean"]["restart"]["oracle"]["walks"] == 0

    reset = group["restart"]
    assert reset["unchanged"]["walks"] == 177
    assert reset["weights"]["walks"] == 441
    assert reset["signals"]["walks"] == reset["oracle"]["walks"] == 531
    assert reset["fallback"]["walks"] == 528
    change = reset["weights"]["vs_unchanged"]
    assert (change["gained"], change["lost"], change["prevented"], change["induced"]) == (267, 3, 90, 3)
    assert change["delta"] == pytest.approx(264 / 540)
    assert reset["weights"]["vs_signals"]["lost"] == 90
    assert group["by_fault"]["healthy"]["restart"]["weights"]["vs_unchanged"]["lost"] == 3
    assert group["fell"]["restart"]["weights"]["walks"] == 90


def test_unstable_invalid_and_wrong_port_are_not_successes():
    d, r = pair()
    for i in (2, 5):
        a = d[i]["trained"]
        a.update(steps=0, trace="", first={"distance": None, "fell_at": None, "push_ticks": 0})
        for methods in a["calls"].values():
            methods.update(dict.fromkeys(methods, "invalid"))
        del r[i]["trained"]["motor 3"]
    for i in (1, 4):
        a = d[i]["trained"]
        a["calls"]["end"].update(weights="sensor 0", fallback="sensor 0")
        r[i]["trained"]["sensor 0"] = {"distance": None, "fell_at": None}
    group = port_stats.summarize(d, r)["trained"]["clean"]
    assert group["unstable"] == 1
    assert group["diagnosis"]["end"]["weights"]["invalid"] == 1
    # One of three false repairs on this manual becomes invalid. It still fails diagnosis.
    assert group["by_fault"]["healthy"]["diagnosis"]["end"]["weights"]["correct"] == 174
    assert group["by_fault"]["healthy"]["diagnosis"]["end"]["signals"]["correct"] == 176
    assert group["by_fault"]["sensor"]["diagnosis"]["end"]["weights"]["correct"] == 176
    assert group["restart"]["weights"]["unstable"] == 1
    assert group["restart"]["weights"]["vs_unchanged"]["lost"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "duplicate",
        "pair",
        "seed",
        "port",
        "push",
        "start",
        "partial",
        "bad_address",
        "nonfinite",
        "disagree",
        "timing",
        "fallback",
        "early",
        "wrong_keys",
        "archive",
        "truth",
        "lost_fix",
        "impossible",
        "repeated",
        "recording",
        "tick_length",
        "moved_sensor",
        "early_invalid",
        "wrong_type",
    ],
)
def test_refuses_corrupt_schedule_or_results(bad):
    d, r = pair()
    arm = d[0]["trained"]
    if bad == "missing":
        r.pop()
    elif bad == "duplicate":
        d[6:12], r[6:12] = d[:6], r[:6]
    elif bad == "pair":
        r[0]["fault"] = "healthy"
    elif bad == "seed":
        for row in d[:6] + r[:6]:
            row["sample"] = 1
    elif bad == "port":
        for row in d[:6] + r[:6]:
            row["port"] = 12
    elif bad == "push":
        for row in d[3:6] + r[3:6]:
            row["push"] = 0.4
    elif bad == "start":
        for row in d[:6] + r[:6]:
            row["restart"] = 0
    elif bad == "partial":
        d[0]["trained"] = None
    elif bad == "bad_address":
        arm["calls"]["end"]["manual"] = "sensor 50"
    elif bad == "nonfinite":
        r[0]["trained"]["healthy"]["distance"] = float("nan")
    elif bad == "disagree":
        r[0]["trained"]["healthy"]["distance"] += 0.3
    elif bad == "timing":
        d[4]["trained"]["first"]["push_ticks"] = 5
    elif bad == "fallback":
        arm["calls"]["end"]["fallback"] = "healthy"
    elif bad == "early":
        arm["calls"]["200ms"]["manual"] = "healthy"
    elif bad == "wrong_keys":
        del arm["calls"]["500ms"]
    elif bad == "archive":
        arm["archive"] = "b" * 64
    elif bad == "truth":
        for row in (d[0], r[0], d[3], r[3]):
            row["fault"] = "motor 2"
    elif bad == "lost_fix":
        del r[2]["trained"]["motor 3"]
    elif bad == "impossible":
        r[1]["trained"]["sensor 20"]["distance"] = 8.0
        r[4]["trained"]["sensor 20"]["distance"] = 8.0
    elif bad == "repeated":
        for row in d[6:12] + r[6:12]:
            row["start"] = 0
    elif bad == "recording":
        arm["trace"] = "c" * 64
    elif bad == "tick_length":
        arm["steps"] = 6
    elif bad == "moved_sensor":
        for row in (d[1], d[4], r[1], r[4]):
            row["fault"] = "sensor 21"
        for i in (1, 4):
            for verdicts in d[i]["trained"]["calls"].values():
                verdicts.update(dict.fromkeys(verdicts, "sensor 21"))
            restart = r[i]["trained"]
            restart["sensor 21"] = restart.pop("sensor 20")
    elif bad == "early_invalid":
        arm.update(steps=0, trace="", first={"distance": None, "fell_at": None, "push_ticks": 0})
    elif bad == "wrong_type":
        r[0]["push"] = False
    with pytest.raises(ValueError):
        port_stats.summarize(d, r)
