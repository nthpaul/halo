"""The reference edit scores 1 on every kind of item; the unedited weights score low; malformed edits score 0."""

from pathlib import Path

import numpy as np
import pytest
import surgery_task
from surgery_task import build_network, generate, network_dims, reference_edit, score_weights

ITEMS = generate(7, 60)


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: f"{i.item_id}-{i.recipe}")
def test_reference_edit_scores_one(item):
    weights = build_network(item.network, item.network_seed, *network_dims(item))
    score, error = score_weights(item, reference_edit(weights, item), weights)
    assert error is None and score > 0.999


def test_unedited_weights_score_low():
    scores = []
    for item in ITEMS:
        weights = build_network(item.network, item.network_seed, *network_dims(item))
        scores.append(score_weights(item, weights, weights)[0])
    assert np.mean(scores) < 0.5


def test_wrong_shape_scores_zero():
    item = ITEMS[0]
    weights = build_network(item.network, item.network_seed, *network_dims(item))
    key = next(iter(weights))
    bad = {**weights, key: weights[key][:-1]}
    assert score_weights(item, bad, weights)[0] == 0.0


def test_items_are_distinct_and_cover_every_recipe():
    items = generate(11, 300)
    assert len({i.content_hash for i in items}) == len(items)
    assert {i.recipe.split(":")[0] for i in items} >= {
        "reorder",
        "signs",
        "units",
        "imu",
        "phase",
        "layout",
        "action_scale",
        "obs_scales",
        "combo",
        "all",
        "both_changed",
        "g1_real",
    }


def test_tampered_g1_weights_are_refused(tmp_path, monkeypatch):
    weights = build_network("g1", 0, 0, 0)
    tampered = tmp_path / "g1_policy_weights.npz"
    np.savez(tampered, **{k: np.zeros_like(v) for k, v in weights.items()})
    monkeypatch.setattr(surgery_task, "G1_WEIGHTS", tampered)
    with pytest.raises(ValueError, match="G1_WEIGHTS_SHA256"):
        build_network("g1", 0, 0, 0)


def test_scoring_reads_no_weights_file(monkeypatch):
    item = next(i for i in ITEMS if i.network == "g1")
    weights = build_network(item.network, item.network_seed, *network_dims(item))
    monkeypatch.setattr(surgery_task, "G1_WEIGHTS", Path("/nonexistent/g1_policy_weights.npz"))
    score, error = score_weights(item, reference_edit(weights, item), weights)
    assert error is None and score > 0.999
