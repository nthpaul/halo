"""Hardware-datasheet items: the reference edit is exact, the unedited weights fail, the harness scores a program."""

import numpy as np
import pytest
from surgery_harness import score_completion
from surgery_hw import edit_maps, generate, obs_size, reference_edit, score_weights
from surgery_hw_prompt import render
from surgery_task import input_key, output_prefix

ITEMS = generate(3, 40)


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: f"{i.item_id}-{i.recipe}")
def test_reference_edit_scores_one(item):
    weights = item.weights()
    score, error = score_weights(item, reference_edit(weights, item), weights)
    assert error is None and score > 0.999


def test_padded_unedited_weights_score_low():
    scores = []
    for item in ITEMS:
        weights = item.weights()
        key = input_key(weights)
        width = min(obs_size(item.target), weights[key].shape[1])
        padded = np.zeros((weights[key].shape[0], obs_size(item.target)))
        padded[:, :width] = weights[key][:, :width]
        scores.append(score_weights(item, {**weights, key: padded}, weights)[0])
    assert np.mean(scores) < 0.1


def test_wrong_input_width_scores_zero():
    item = next(i for i in ITEMS if obs_size(i.target) != i.weights()[input_key(i.weights())].shape[1])
    score, error = score_weights(item, item.weights(), item.weights())
    assert score == 0.0 and "shape" in error


def test_program_through_harness_scores_one():
    for item in ITEMS[:4]:
        t, c, a, e = edit_maps(item)
        key, head = input_key(item.weights()), output_prefix(item.weights())
        text = f"""```python
import numpy as np
T, C, A, E = np.array({t.tolist()}), np.array({c.tolist()}), np.array({a.tolist()}), np.array({e.tolist()})
def edit(w):
    out = dict(w)
    out["{key}"] = w["{key}"] @ T
    out["{key.replace("weight", "bias")}"] = w["{key.replace("weight", "bias")}"] + w["{key}"] @ C
    out["{head}.weight"] = A @ w["{head}.weight"]
    out["{head}.bias"] = A @ w["{head}.bias"] + E
    return out
```"""
        result = score_completion(text, item)
        assert result["error"] is None and result["score"] > 0.999, result


def test_prompt_states_b_width():
    item = ITEMS[0]
    assert f"observation length ({obs_size(item.target)})" in render(item)
