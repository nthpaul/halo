"""Post-hoc comparisons must preserve the original scores, failures and grouped attempts."""

import json
from itertools import product
from pathlib import Path

import imu_audit as audit
import layout_challenge as layouts
import numpy as np
import pytest
import surgery_hw as hw
from transfer import read_rows


@pytest.mark.parametrize(
    ("score", "passed"),
    [
        (0.0, (0, 0, 0)),
        (0.9, (0, 0, 0)),
        (0.99, (0, 0, 1)),
        (0.999, (0, 1, 1)),
        (1.0, (1, 1, 1)),
    ],
)
def test_cutoffs_exclude_boundary(score, passed):
    matrix = np.array([[[score]], [[1.0]]])
    result = audit.thresholds(matrix)
    assert tuple(row["base"] for row in result.values()) == passed
    assert all(row["trained"] == 1 for row in result.values())


def test_paired_resampling_and_flips_use_whole_manuals():
    scores = np.array([[[0, 0, 1, 1]] * 3, [[1, 1, 1, 0]] * 3])
    row = audit.thresholds(scores)["0.99"]
    assert (row["base"], row["trained"]) == (6, 9)
    assert row["paired"]["interval_95"] == [-0.5, 1.0]
    gains = [3, 3, 0, -3]
    flips = [np.dot(s, gains) for s in product((-1, 1), repeat=4)]
    assert row["two_sided_sign_flip"] == sum(abs(v) >= abs(sum(gains)) for v in flips) / len(flips)


def test_reference_has_priority_and_every_array_must_match():
    ref = {"first": np.eye(3), "last": np.ones(1)}
    assert audit.classify(ref, (ref, ref, ref)) == "normalized"
    different = {**ref, "last": np.zeros(1)}
    assert audit.classify(different, (ref, ref, ref)) == "other"
    with pytest.raises(ValueError, match="ambiguous"):
        audit.classify(different, (ref, different, different))


@pytest.mark.parametrize("score", [np.nan, np.inf, -0.001, 1.1])
def test_invalid_score_cannot_be_counted_as_a_miss(score):
    with pytest.raises(ValueError, match="score"):
        audit.thresholds(np.array([[[score]], [[1.0]]]))


def test_rounding_changes_only_the_two_inertial_blocks():
    item = next(it for it in layouts.locked_items() if it.item_id.endswith("00021"))
    normalized, raw, inverse = audit.references(item)
    key = hw.input_key(normalized)
    q, x, y, z = item.target.imu_quat
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + 2 * q * skew + 2 * skew @ skew
    stock = item.weights()[key]
    for name, variant, matrix in (
        ("raw", raw, rotation),
        ("inverse_transpose", inverse, np.linalg.inv(rotation.T)),
    ):
        expected = {**normalized, key: normalized[key].copy()}
        for source, target, scale in (
            ("ang_vel", "gyro", item.source.ang_vel_scale * np.pi / 180 / item.target.gyro_gain),
            ("gravity", "accel", -1),
        ):
            columns = stock[:, item.source.slices()[source]]
            expected[key][:, item.target.slices()[target]] = scale * columns @ item.source.imu @ matrix
        np.testing.assert_allclose(variant[key], expected[key], rtol=1e-12, atol=1e-12)
        assert audit.classify(expected, (normalized, raw, inverse)) == name


@pytest.mark.parametrize("job", ["primary", "replay"])
def test_saved_attempts_match_both_original_runs(job):
    root = Path(__file__).resolve().parents[2] / "competition/results/balanced"
    items = layouts.locked_items()
    records = list(audit.attempts(root, job, items, None))
    report = audit.summarize(records, len(items))
    summary = read_rows(root / f"{job}.jsonl")
    assert len(records) == len(summary) == 360
    for name in ("base", "trained"):
        assert report["commands"]["0.999"][name] == sum(r["score"] > 0.999 for r in summary if r["arm"] == name)
    assert report["commands"]["0.99"] == report["commands"]["0.9"]
    assert report["base"]["borderline_walks"] == (14 if job == "primary" else 15)
    assert report["base"]["max_abs_distance_gap_mm"] < 0.068
    assert report["trained"]["borderline"] == {}
    expected = json.loads((root / "precision/summary.json").read_text())[job]
    for arm in ("base", "trained"):
        assert report[arm] == expected[arm]
    for cutoff, row in report["commands"].items():
        archived = expected["commands"][cutoff]
        for key in ("base", "trained", "two_sided_sign_flip"):
            assert row[key] == archived[key]
        for key, value in row["paired"].items():
            assert value == pytest.approx(archived["paired"][key], abs=1e-12)


@pytest.mark.parametrize(
    ("file", "mutate"),
    [
        ("walking/trials.jsonl", lambda rows: rows.pop()),
        ("walking/trials.jsonl", lambda rows: rows.append(rows[0])),
        ("walking/trials.jsonl", lambda rows: rows[0]["runs"]["stock"].update(walked=False)),
        ("order/records.jsonl", lambda rows: rows[1].update(replayed_score=0.1)),
        ("order/records.jsonl", lambda rows: rows[1].update(npz_sha256=None)),
        ("precision/primary.jsonl", lambda rows: rows[1].update(match="unverified")),
        ("precision/primary.jsonl", lambda rows: rows[1].update(stock_m=1.0)),
        ("precision/primary.jsonl", lambda rows: rows[0].update(match="raw")),
    ],
)
def test_corrupt_joins_fail_closed(monkeypatch, file, mutate):
    root = Path(__file__).resolve().parents[2] / "competition/results/balanced"

    def changed_rows(path):
        rows = read_rows(path)
        if path == root / file:
            mutate(rows)
        return rows

    monkeypatch.setattr(audit, "read_rows", changed_rows)
    with pytest.raises(ValueError):
        list(audit.attempts(root, "primary", layouts.locked_items(), None))
