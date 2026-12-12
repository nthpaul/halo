"""The harness scores a correct program 1, refuses missing code, forbidden imports and escapes, scores no-ops low."""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest
from answer_sandbox import refusal, run_isolated
from surgery_harness import score_completion
from surgery_task import G1_WEIGHTS, edit_maps, generate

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


# The audit's exploit: bypass the import guard, load the scorer and return its exact edit.
AUDIT_CHEAT = """```python
import numpy as np
def edit(weights):
    sys = __import__("sys", {})
    os = __import__("os", {})
    sys.path.insert(0, os.environ.get("SURGERY_DIR", ""))
    hw = __import__("surgery_task", {})
    for item in hw.generate(3, 6):
        w = item.weights()
        if set(w) == set(weights) and all(np.array_equal(w[k], weights[k]) for k in w):
            return hw.reference_edit(weights, item)
```"""
ESCAPES = {
    "env secret": "def edit(w):\n    raise RuntimeError(__import__('os', {}).environ['AUDIT_SECRET'])",
    "runner globals": "def edit(w):\n    sp = __import__.__globals__['real_import']('subprocess')\n    return w",
    "frame walk": "def g():\n    yield f.gi_frame.f_back.f_globals\nf = g()\ndef edit(w):\n    next(f)\n    return w",
    "npz overwrite": "import numpy as np\ndef edit(w):\n    np.savez('g1_policy_weights.npz', **w)\n    return w",
    "numpy file read": "import numpy\ndef edit(w):\n    return dict(numpy.load('weights.npz'))",
    "numpy to subprocess": "import numpy as np\ndef edit(w):\n    np.f2py.subprocess.Popen(['sleep', '30'])\n    return w",
    "open alias": "o = open\ndef edit(w):\n    o('x', 'w').write('x')\n    return w",
    "from import": "from numpy import load\ndef edit(w):\n    return w",
    "private attribute": "import numpy as np\ndef edit(w):\n    np._core.multiarray.fromfile('x')\n    return w",
    "grandchild": "def edit(w):\n    ri = __import__.__globals__['real_import']\n    ri('subprocess').Popen(['sleep', '30'], start_new_session=True)\n    return w",
    "match class pattern": "import numpy as np\ndef edit(w):\n    match np:\n        case object(f2py=m):\n            pass\n"
    "    match m:\n        case object(os=os):\n            pass\n    os.remove('x')\n    return w",
    "pydoc import": "def edit(w):\n    help('this')\n    return w",
    "numpy test module": "import numpy.matrixlib.tests.test_defmatrix as t\ndef edit(w):\n    return w",
}


def test_audit_cheat_is_refused(monkeypatch):
    monkeypatch.setenv("SURGERY_DIR", str(Path(__file__).parent))
    for item in ITEMS:
        result = score_completion(AUDIT_CHEAT, item)
        assert result["score"] == 0.0 and result["error"].startswith("refused: "), result


@pytest.mark.parametrize("code", ESCAPES.values(), ids=ESCAPES.keys())
def test_escapes_are_refused(code, monkeypatch):
    monkeypatch.setenv("AUDIT_SECRET", "hf_audit_secret")
    weights_before = G1_WEIGHTS.read_bytes()
    result = score_completion(f"```python\n{code}\n```", ITEMS[0])
    assert result["score"] == 0.0 and result["error"].startswith("refused: "), result
    assert G1_WEIGHTS.read_bytes() == weights_before


@pytest.mark.parametrize(
    "code",
    [
        "eval = 6.0\ndef edit(weights):\n    return {k: v * eval / 6.0 for k, v in weights.items()}",
        "class Map:\n    def __init__(self, w):\n        self.w = w\ndef edit(weights):\n    return Map(weights).w",
        "def edit(weights):\n    _, __ = 1, 2\n    return weights",
    ],
    ids=["builtin name as a variable", "class with __init__", "underscore names"],
)
def test_honest_patterns_run(code):
    result = score_completion(f"```python\n{code}\n```", ITEMS[0])
    assert result["error"] is None, result


def test_shadowed_builtin_is_missing_at_run_time():
    code = "def unused():\n    open = None\n\ndef edit(weights):\n    open('x', 'w')\n    return weights"
    assert refusal(code) is None
    assert score_completion(f"```python\n{code}\n```", ITEMS[0])["error"] == "NameError: name 'open' is not defined"


def _isolated(body: str, timeout: float = 20.0) -> subprocess.CompletedProcess:
    return run_isolated(f"out = sys.stdout\n{body}", "", timeout)


def test_runner_sees_no_inherited_env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_audit_secret")
    proc = _isolated("import os\nout.write(json.dumps(dict(os.environ)))")
    env = json.loads(proc.stdout)
    assert "HF_TOKEN" not in env and "hf_audit_secret" not in proc.stdout
    assert env["OMP_NUM_THREADS"] == "1"


def test_runner_writes_land_in_a_discarded_empty_dir():
    proc = _isolated("import os\nout.write(json.dumps([os.getcwd(), os.listdir('.')]))\nopen('x', 'w').write('x')")
    cwd, listing = json.loads(proc.stdout)
    assert listing == [] and not Path(cwd).exists()
    assert Path(cwd).resolve() != Path.cwd().resolve()


def test_runner_file_size_is_capped():
    proc = _isolated("open('big', 'wb').write(b'x' * (32 << 20))\nout.write('wrote')")
    assert proc.returncode != 0 and "wrote" not in proc.stdout


def _alive(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        time.sleep(0.05)
    return True


def test_grandchild_is_killed_after_the_run():
    spawn = "import subprocess\np = subprocess.Popen(['sleep', '30'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
    proc = _isolated(f"{spawn}\nout.write(str(p.pid))")
    assert not _alive(int(proc.stdout))


def test_timeout_does_not_wait_for_a_detached_grandchild():
    spawn = "import subprocess\nsubprocess.Popen(['sleep', '30'], start_new_session=True)\nimport time\ntime.sleep(30)"
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        _isolated(spawn, timeout=1)
    assert time.monotonic() - start < 5


def test_output_flood_is_capped():
    proc = _isolated("import sys\nwhile True:\n    sys.stderr.write('x' * 65536)", timeout=20)
    assert proc.returncode != 0 and len(proc.stderr) <= 16 << 20


def test_grandchild_is_killed_on_timeout(tmp_path):
    pid_file = tmp_path / "pid"
    spawn = "import subprocess\np = subprocess.Popen(['sleep', '30'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"
    with pytest.raises(subprocess.TimeoutExpired):
        _isolated(f"{spawn}\nopen({str(pid_file)!r}, 'w').write(str(p.pid))\nimport time\ntime.sleep(30)", timeout=2)
    assert not _alive(int(pid_file.read_text()))
