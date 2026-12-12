"""Tests for the retargeting task: scorer, harness, references and the item generator."""

import sys
from dataclasses import replace

import numpy as np
import pytest
from disjoint import MapIndex, select
from eval import EVAL_SEEDS, TRAIN_SEEDS
from eval import main as eval_main
from harness import score_completion
from items import BASE_FILES, ROBOTS_DIR, Item, find_overlap, generate, load_base, rename, scale_links, tilt_hip_pitch
from references import fit_least_squares, identity_code, identity_index, linear_map_code
from score import score_map


@pytest.fixture(scope="module")
def rename_item() -> Item:
    item = generate(0, 1)[0]
    assert item.recipe.startswith("rename:")
    return item


@pytest.fixture(scope="module")
def tilt_item() -> Item:
    g1 = load_base("g1")
    return Item("tilt30", "tilt(30.0)", replace(g1, model="source"), replace(tilt_hip_pitch(g1, 30.0), model="target"))


def _by_position(item: Item):
    pairs = dict(zip(item.target.joint_names, item.source.joint_names, strict=True))
    return lambda q: {t: q[s] for t, s in pairs.items()}


def _linear(item: Item, a: np.ndarray, b: np.ndarray):
    names = item.target.joint_names
    return lambda q: dict(zip(names, a @ np.array(list(q.values())) + b, strict=True))


def test_exact_answer_on_pure_rename_scores_one(rename_item):
    assert score_map(_by_position(rename_item), rename_item) > 0.9999
    pairs = dict(zip(rename_item.target.joint_names, rename_item.source.joint_names, strict=True))
    completion = f"The joints line up by position.\n```python\nPAIRS = {pairs!r}\n\ndef retarget(q_src):\n"
    completion += "    return {t: q_src[s] for t, s in PAIRS.items()}\n```\n"
    assert score_completion(completion, rename_item)["score"] > 0.9999


def test_identity_on_tilt_scores_clearly_below_least_squares(tilt_item):
    assert identity_index(tilt_item) == list(range(6))
    identity = score_map(_by_position(tilt_item), tilt_item)
    least_squares = score_map(_linear(tilt_item, *fit_least_squares(tilt_item)), tilt_item)
    assert identity + 0.1 < least_squares < 1.0


def test_harness_matches_in_process_score(tilt_item):
    a, b = fit_least_squares(tilt_item)
    in_process = score_map(_linear(tilt_item, a, b), tilt_item)
    via_harness = score_completion(linear_map_code(tilt_item, a, b), tilt_item)
    assert via_harness["error"] is None
    assert via_harness["score"] == pytest.approx(in_process, abs=1e-4)
    assert score_completion(identity_code(tilt_item), tilt_item)["score"] < in_process - 0.1


BODY = "def retarget(q_src):\n"


@pytest.mark.parametrize(
    ("completion", "error"),
    [
        ("I think the map is the identity.", "no ```python code block"),
        ("```python\ndef retarget(q_src) return q_src\n```", "code failed to load: SyntaxError"),
        ("```python\nimport os\n" + BODY + "    return {}\n```", "import of 'os' is not allowed"),
        ("```python\n" + BODY + "    import subprocess\n    return {}\n```", "import of 'subprocess' is not allowed"),
        ("```python\nretarget = 3\n```", "no callable retarget defined"),
        ("```python\n" + BODY + "    return [0.0]\n```", "retarget returned list, not dict"),
        ("```python\n" + BODY + "    return dict(q_src, extra=0.0)\n```", "wrong keys"),
        ("```python\n" + BODY + "    return {k: 'x' for k in TARGET}\n```", "is str, not a number"),
        (
            "```python\n" + BODY + "    raise ValueError('nope')\n```",
            "256 of 256 poses failed; first: pose 0: ValueError",
        ),
        ("```python\n" + BODY + "    return {k: float('nan') for k in TARGET}\n```", "non-finite value"),
        ("```python\n" + BODY + "    while True:\n        pass\n```", "timed out"),
    ],
)
def test_broken_completion_scores_zero_with_its_error(rename_item, completion, error):
    completion = completion.replace("TARGET", repr(rename_item.target.joint_names))
    result = score_completion(completion, rename_item, timeout=3.0)
    assert result["score"] == 0.0
    assert error in result["error"]


def test_last_code_block_is_scored(rename_item):
    good = identity_code(rename_item)
    assert score_completion("```python\nraise SystemExit\n```\nOn reflection:\n" + good, rename_item)["score"] > 0.9999


def test_generator_is_deterministic_and_seeds_differ():
    first, again, other = generate(3, 27), generate(3, 27), generate(4, 27)
    assert [it.to_dict() for it in first] == [it.to_dict() for it in again]
    assert len({it.content_hash for it in first}) == len(first)
    assert find_overlap(first, other) == []
    assert {it.recipe.split(":")[0] for it in first} >= {"tilt", "ankle_swap", "hip_perm", "h2_like", "combo"}


def test_overlap_check_catches_a_duplicate():
    train, held_out = generate(5, 10), generate(6, 4)
    assert find_overlap(train, held_out) == []
    copied = replace(train[7], item_id="fresh-id")
    assert find_overlap(train, [*held_out, copied]) == [(train[7].item_id, "fresh-id")]
    assert find_overlap(train, [train[2]]) == [(train[2].item_id, train[2].item_id)]


ESCAPES = {
    "scorer import": BODY + "    score = __import__('references', {})\n    return {}",
    "env secret": BODY + "    raise RuntimeError(__import__('os', {}).environ['AUDIT_SECRET'])",
    "robot file overwrite": f"{BODY}    open({str(ROBOTS_DIR / BASE_FILES['g1'])!r}, 'w').write('')\n    return {{}}",
    "grandchild": BODY
    + "    __import__('subprocess', {}).Popen(['sleep', '30'], start_new_session=True)\n    return {}",
    "numpy to os": "import numpy as np\n" + BODY + "    np.f2py.os.remove('x')\n    return {}",
    "match class pattern": "import numpy as np\n"
    + BODY
    + "    match np:\n        case object(f2py=m):\n            pass\n    match m:\n        case object(subprocess=sp):\n"
    "            pass\n    sp.run(['true'])\n    return {}",
}


@pytest.mark.parametrize("code", ESCAPES.values(), ids=ESCAPES.keys())
def test_escapes_are_refused(rename_item, code, monkeypatch):
    monkeypatch.setenv("AUDIT_SECRET", "hf_audit_secret")
    robot_before = (ROBOTS_DIR / BASE_FILES["g1"]).read_bytes()
    result = score_completion(f"```python\n{code}\n```", rename_item)
    assert result["score"] == 0.0 and result["error"].startswith("refused: "), result
    assert (ROBOTS_DIR / BASE_FILES["g1"]).read_bytes() == robot_before


def test_shadowed_builtin_is_missing_at_run_time(rename_item):
    code = "def unused():\n    open = None\n\n" + BODY + "    open('x', 'w')\n    return {}"
    result = score_completion(f"```python\n{code}\n```", rename_item)
    assert result["score"] == 0.0 and "NameError: name 'open' is not defined" in result["error"]


@pytest.mark.parametrize(("task", "seed"), [("retarget", 2001), ("retarget", 2012), ("surgery_hw", 1), ("surgery", 8)])
def test_eval_refuses_a_training_seed(task, seed, monkeypatch, tmp_path, capsys):
    argv = ["eval.py", "--task", task, "--model", "m", "--item_seed", str(seed), "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        eval_main()
    assert "training seeds" in capsys.readouterr().err


def _near(a: Item, b: Item) -> bool:
    index = MapIndex()
    index.add(b)
    return index.near(a)


def test_near_ignores_names_and_lengths_but_not_geometry(tilt_item):
    renamed = replace(tilt_item, target=rename(tilt_item.target, np.random.default_rng(0)))
    longer = replace(tilt_item, target=scale_links(tilt_item.target, [1.2] * (len(tilt_item.target.bodies) - 1)))
    near = replace(tilt_item, target=tilt_hip_pitch(load_base("g1"), 30.4))
    other = replace(tilt_item, target=tilt_hip_pitch(load_base("g1"), 33.0))
    assert _near(renamed, tilt_item) and _near(longer, tilt_item) and _near(near, tilt_item)
    assert not _near(other, tilt_item)


def test_near_catches_reviewed_neighbours():
    # Same cross-robot flip at two link scales, and a 19.0 vs 19.3 degree tilt: rounding bins missed both.
    assert _near(generate(1100, 179)[178], generate(1100, 89)[88])
    assert _near(generate(1100, 128)[127], generate(2012, 38)[37])


def test_disjoint_set_is_near_nothing_seen_and_no_other_pick():
    picked = select(1100, 60, 1200)
    seen = [it for s in TRAIN_SEEDS["retarget"] for it in generate(s, 100)]
    seen += [it for s in EVAL_SEEDS for it in generate(s, 60)]
    index = MapIndex()
    for item in seen:
        index.add(item)
    assert len(picked) == 60
    assert not any(index.near(item) for item in picked)
    assert not any(_near(a, b) for i, a in enumerate(picked) for b in picked[:i])
    assert [it.item_id for it in picked] == [it.item_id for it in select(1100, 60, 1200)]
    with pytest.raises(SystemExit):
        select(1000, 60, 1200)
