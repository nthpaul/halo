"""The reference edit scores 1 on every kind of item; the unedited weights score low; malformed edits score 0."""

import numpy as np
import pytest
from surgery_task import network_dims, build_network, generate, reference_edit, score_weights

ITEMS = generate(7, 60)


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: f"{i.item_id}-{i.recipe}")
def test_reference_edit_scores_one(item):
    weights = build_network(item.network, item.network_seed, *network_dims(item))
    score, error = score_weights(item, reference_edit(weights, item))
    assert error is None and score > 0.999


def test_unedited_weights_score_low():
    scores = []
    for item in ITEMS:
        weights = build_network(item.network, item.network_seed, *network_dims(item))
        scores.append(score_weights(item, weights)[0])
    assert np.mean(scores) < 0.5


def test_wrong_shape_scores_zero():
    item = ITEMS[0]
    weights = build_network(item.network, item.network_seed, *network_dims(item))
    key = next(iter(weights))
    bad = {**weights, key: weights[key][:-1]}
    assert score_weights(item, bad)[0] == 0.0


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
