"""The harness scores a correct program 1 and refuses missing code, forbidden imports and no-op edits."""

from surgery_harness import score_completion
from surgery_task import edit_maps, generate

ITEMS = generate(3, 6)


def _perfect_answer(item) -> str:
    t, c, a, e = edit_maps(item)
    return f"""Here is the edit.
```python
import numpy as np
T = np.array({t.tolist()})
C = np.array({c.tolist()})
A = np.array({a.tolist()})
E = np.array({e.tolist()})

def edit(weights):
    out = {{k: v.copy() for k, v in weights.items()}}
    w_in = "{{input_key_name}}"
    b_in = w_in.replace("weight", "bias")
    out[w_in] = weights[w_in] @ T
    out[b_in] = weights[b_in] + weights[w_in] @ C
    head = "{{head}}"
    out[head + ".weight"] = A @ weights[head + ".weight"]
    out[head + ".bias"] = A @ weights[head + ".bias"] + E
    return out
```"""


def test_perfect_program_scores_one():
    for item in ITEMS:
        key = "lstm.weight_ih_l0" if item.network.startswith(("lstm", "g1")) else "mlp.0.weight"
        head = {
            "lstm-64-32": "actor.2",
            "lstm-32-32": "actor.2",
            "g1": "actor.2",
            "mlp-128-64": "mlp.4",
            "mlp-64-64-32": "mlp.6",
        }[item.network]
        text = _perfect_answer(item).replace("{input_key_name}", key).replace("{head}", head)
        result = score_completion(text, item)
        assert result["error"] is None and result["score"] > 0.999, (item.recipe, result)


def test_refusals():
    item = ITEMS[0]
    assert score_completion("no code here", item)["error"] == "no ```python code block"
    forbidden = "```python\nimport os\ndef edit(w):\n    return w\n```"
    assert "not allowed" in score_completion(forbidden, item)["error"]
    noop = score_completion("```python\ndef edit(w):\n    return w\n```", item)
    assert noop["error"] is None and noop["score"] < 0.2


def test_numpy_annotation_without_numpy_import_runs():
    item = ITEMS[0]
    text = "```python\nimport numpy as np\ndef edit(weights: dict[str, numpy.ndarray]) -> dict[str, numpy.ndarray]:\n    return weights\n```"
    assert score_completion(text, item)["error"] is None
