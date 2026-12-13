"""Tests of fixed-seed retry selection, the matched denominator and actual G1 control replay."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import retry_walking as rw
from prompt_variants import question


def test_pack_matches_the_archive_layout_without_copying_answer_text(tmp_path):
    shared = {
        "item_id": "case",
        "recipe": "g1_real:direct",
        "prompt_sha256": "0" * 64,
        "score": 0,
        "finish_reason": "stop",
        "completion_tokens": 45,
        "error": "internal example",
        "content": "private example",
    }
    for group, name, role in [
        ("primary", "final/base", "base"),
        ("replay", "replication/trained", "trained"),
        ("example", "example", "base"),
        ("notes", "notes/base", "base"),
        ("budget", "budget/result/example", "example"),
    ]:
        for seed in range(3):
            directory = tmp_path / name / f"seed{seed}"
            directory.mkdir(parents=True)
            row = {**shared, "seed": seed, "request_seed": seed * 1_000_003}
            (directory / "answers.jsonl").write_text(json.dumps(row) + "\n")
        packed = rw.compact_arm(tmp_path, group, role)
        assert [r["seed"] for r in packed] == [0, 1, 2]
        assert all(r["arm"] == role and r["error"] == "failed" for r in packed)
        assert "example" not in json.dumps([{k: v for k, v in r.items() if k != "arm"} for r in packed])
        assert packed[0]["answer_sha256"] == hashlib.sha256(shared["content"].encode()).hexdigest()


def test_separate_answer_seed_from_fresh_start_schedule():
    assert rw.starts("primary", 0) == [1842000, 1842001, 1842002]
    for group in ("primary", "replay", "example", "notes"):
        assert rw.starts(group, 59) == [1842177, 1842178, 1842179]
    assert rw.starts("budget", 0) == [1843000, 1843001, 1843002]
    assert rw.starts("budget", 59) == [1843177, 1843178, 1843179]
    assert [s for i in range(60) for s in rw.starts("mixed", i)] == list(range(1844000, 1844180))


def test_selection_does_not_look_at_grades():
    groups = [[None, None, None], ["failed", None, None], ["failed", "failed", None], ["failed"] * 3]
    rows = [{"error": flags[s]} for s in range(3) for flags in groups]
    assert rw.select(rows, 4) == [0, 1, 2, None]
    with pytest.raises(ValueError):
        rw.select(rows[:-1], 4)


def test_missing_and_bad_edits_keep_the_denominator():
    def outcome(seed, *statuses):
        return {"accepted_seed": seed, "runs": [{"status": s} for s in statuses]}

    cases = [
        outcome(0, "fell", "short", "walked"),
        outcome(1, "walked", "walked", "walked"),
        outcome(2, "invalid", "unstable", "walked"),
        outcome(None, "missing", "missing", "missing"),
    ]
    first = rw.measure(cases, "first")
    assert (first["attempts"], first["no_edit"], first["walked"], first["total"], first["all_three"]) == (
        4,
        3,
        1,
        12,
        0,
    )
    assert first["status"]["missing"] == 9
    retry = rw.measure(cases, "retry")
    assert (retry["attempts"], retry["no_edit"], retry["walked"], retry["total"], retry["all_three"]) == (
        9,
        1,
        5,
        12,
        1,
    )
    assert retry["status"] == {"fell": 1, "short": 1, "walked": 5, "invalid": 1, "unstable": 1, "missing": 3}


def test_resampling_keeps_one_manual_together():
    def case(seed, status):
        return {"accepted_seed": seed, "runs": [{"status": status}] * 3}

    left = [case(1, "walked"), case(None, "missing")]
    right = [case(0, "fell"), case(2, "walked")]
    results = rw.compare(left, right)
    assert results["first"]["delta_pp"] == 0
    assert results["retry"]["delta_pp"] == 0
    assert results["retry"]["interval_95_pp"] == [-100.0, 100.0]
    assert rw.compare(left, [case(0, "walked")] * 2)["retry"]["delta_pp"] == 50.0


def test_wrong_local_score_stops_the_run(tmp_path):
    walking = pytest.importorskip("walking")
    item = walking.surgery_hw.generate(1000, 3)[2]
    archive = tmp_path / "trial.npz"
    np.savez(archive, **walking.surgery_hw.reference_edit(item.weights(), item))
    with pytest.raises(ValueError, match="score mismatch"):
        rw.load_selected(item, archive, 0.999)


def test_same_repair_on_three_starts(tmp_path):
    walking = pytest.importorskip("walking")
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM to run the physics test")
    model = walking.load_scene(Path(root) / "resources/robots/g1_description/scene.xml")
    item = walking.surgery_hw.generate(1000, 3)[2]
    archive = tmp_path / "selected.npz"
    np.savez(archive, **walking.surgery_hw.reference_edit(item.weights(), item))
    inputs = {"base": ([False, True, True], 1, archive, 1.0), "trained": ([False] * 3, None, None, None)}
    record = rw.run_item(model, item, [101, 102, 103], inputs, tmp_path)
    arm = record["arms"]["base"]
    assert arm["npz_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert arm["runs"] == record["controls"]["reference"]
    assert len({r["distance"] for r in arm["runs"]}) == 3
    assert rw.measure([arm], "first")["walked"] == 0
    assert rw.measure([arm], "retry")["walked"] == 3
    assert rw.measure([record["arms"]["trained"]], "retry")["no_edit"] == 1
    assert all(r["status"] == "fell" for r in record["controls"]["rewired"])


def test_records_only_recount_and_matched_long_example(tmp_path, monkeypatch):
    """Two versions of one control differ only by the structural validity of the first answer."""
    item = SimpleNamespace(item_id="manual", content_hash="a" * 64)
    monkeypatch.setattr(rw, "problems", lambda seed: [item])
    for group, names in rw.ARMS.items():
        arms = {}
        for name in names:
            delayed = group == "example" or name == "example"
            arms[name] = {
                "accepted_seed": int(delayed),
                "structural_ok": [not delayed, True, True],
                "npz_sha256": "4" * 64,
                "score": 1.0,
                "measured_score": 1.0,
                "runs": [{"status": "walked"}] * 3,
            }
        row = {
            "item_id": item.item_id,
            "content_hash": item.content_hash,
            "starts": rw.starts(group, 0),
            "controls": {k: [{"status": "fell" if k == "rewired" else "walked"}] * 3 for k in rw.CONTROLS},
            "arms": arms,
        }
        root = tmp_path / group
        root.mkdir()
        (root / "records.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", ["retry_walking", "--recount", "--out", str(tmp_path)])
    before = {p: p.read_bytes() for p in tmp_path.glob("*/records.jsonl")}
    rw.main()
    target = tmp_path / "combined.json"
    report = json.loads(target.read_text())
    long = report["trained_minus_example"]
    assert long["first"]["delta_pp"] == 100.0 and long["retry"]["delta_pp"] == 0.0
    assert long == report["comparisons"]["budget"]["contrasts"]["trained_minus_example"]
    mtime = target.stat().st_mtime_ns
    rw.main()
    assert target.stat().st_mtime_ns == mtime
    assert all(p.read_bytes() == data for p, data in before.items())
    source = tmp_path / "example" / "records.jsonl"
    broken = json.loads(source.read_text())
    broken["controls"]["stock"][0]["status"] = "fell"
    source.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="controls differ"):
        rw.main()
    broken["starts"][0] += 1
    source.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="start order"):
        rw.main()


def test_mixed_replays_only_the_first_runnable_edit_and_recounts_from_compact_data(tmp_path, monkeypatch):
    walking = pytest.importorskip("walking")
    if not (root := os.getenv("UNITREE_RL_GYM")):
        pytest.skip("set UNITREE_RL_GYM to run the physics test")
    item = walking.surgery_hw.generate(1000, 3)[2]
    monkeypatch.setattr(rw, "locked_items", lambda: [item])
    monkeypatch.setattr("prompt_variants.presentation", lambda _: "field")
    exact = walking.surgery_hw.reference_edit(item.weights(), item)
    wrong = {k: np.zeros_like(v) for k, v in exact.items()}
    (tmp_path / "items.jsonl").write_bytes(rw.encode([item.to_dict()]))
    log, out = tmp_path / "primary.jsonl", tmp_path / "retry"
    rows = []
    for arm, candidates in [("base", [wrong, exact, None]), ("trained", [None, None, exact])]:
        for seed, edit in enumerate(candidates):
            if edit is not None:
                folder = tmp_path / "weights" / arm / f"seed{seed}"
                folder.mkdir(parents=True)
                np.savez(folder / f"{item.item_id}.npz", **edit)
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "request_seed": seed * 1_000_003,
                    "item_id": item.item_id,
                    "recipe": item.recipe,
                    "prompt_sha256": hashlib.sha256(question(item, "mixed").encode()).hexdigest(),
                    "answer_sha256": "1" * 64,
                    "finish_reason": "stop",
                    "completion_tokens": 10 + seed,
                    "error": None if edit else "failed",
                    "score": item.score(edit, item.weights())[0] if edit else 0,
                }
            )
    log.write_bytes(rw.encode(rows))
    scene = Path(root) / "resources/robots/g1_description/scene.xml"
    args = ["--logs", str(log), "--out", str(out)]
    monkeypatch.setattr(
        sys, "argv", ["retry_walking", "--mixed", "--source", str(tmp_path), "--scene", str(scene), *args]
    )
    extra = tmp_path / "weights/extra.npz"
    extra.touch()
    with pytest.raises(ValueError, match="archives"):
        rw.main()
    extra.unlink()
    rw.main()
    report = json.loads((out / "summary.json").read_text())
    commands = report["commands"]["arms"]
    assert commands["base"]["retry"]["wrong_edits"] == 1
    assert commands["base"]["retry"]["tokens"] == 10
    assert commands["trained"]["retry"]["tokens"] == 33
    assert report["commands"]["trained_minus_base"]["retry"]["delta"] == 1
    assert report["arms"]["trained"]["first"]["status"]["missing"] == 3
    assert report["arms"]["trained"]["retry"]["all_three"] == 1
    assert report["arms"]["base"]["retry"]["status"]["fell"] == 3
    assert report["retry_minus_first"]["base"]["delta_pp"] == 0
    assert report["retry_minus_first"]["trained"]["all_three"]["interval_95_pp"] == [100.0, 100.0]
    (tmp_path / "weights").rename(tmp_path / "hidden")
    monkeypatch.setitem(sys.modules, "walking", None)
    monkeypatch.setattr(sys, "argv", ["retry_walking", "--verify-mixed", *args])
    rw.main()
    path = out / "records.jsonl"
    row = json.loads(path.read_text())
    row["arms"]["base"]["structural_ok"][1] = False
    path.write_bytes(rw.encode([row]))
    with pytest.raises(ValueError, match="compact"):
        rw.main()
