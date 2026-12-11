"""Score a weight-surgery completion: run its `edit` on the item's weights in an isolated subprocess, then score."""

import json
import os
import re
import subprocess
import sys

import numpy as np
from surgery_hw import HwItem
from surgery_task import Item

TIMEOUT_SECONDS = 60.0
RUNNER_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
CODE_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL)
# Runs under `python3 -I`. The import allow-list only keeps honest answers honest; it is NOT a security sandbox.
RUNNER = r"""
import builtins, json, sys
import numpy

ALLOWED = {"math", "numpy"}
real_import = builtins.__import__

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if (globals or {}).get("__name__") == "__candidate__" and (level or name.split(".")[0] not in ALLOWED):
        raise ImportError(f"import of {name!r} is not allowed; use only math and numpy")
    return real_import(name, globals, locals, fromlist, level)

payload = json.loads(sys.stdin.read())
out = sys.stdout
sys.stdout = sys.stderr
builtins.__import__ = guarded_import
import math
# numpy and math are pre-bound so an annotation such as numpy.ndarray resolves on every Python version (3.14 defers
# annotations, 3.12 and 3.13 evaluate them at def time).
scope = {"__name__": "__candidate__", "__builtins__": builtins, "numpy": numpy, "math": math}
try:
    exec(compile(payload["code"], "<completion>", "exec"), scope)
    fn = scope.get("edit")
    if not callable(fn):
        raise NameError("no callable edit defined")
    weights = {k: numpy.array(v, dtype=numpy.float64) for k, v in payload["weights"].items()}
    result = fn(weights)
    if not isinstance(result, dict):
        raise TypeError(f"edit returned {type(result).__name__}, not dict")
    reply = {"weights": {str(k): numpy.asarray(v, dtype=numpy.float64).tolist() for k, v in result.items()}}
except BaseException as exc:
    reply = {"fatal": f"{type(exc).__name__}: {exc}"[:500]}
out.write(json.dumps(reply))
"""


def extract_code(completion: str) -> str | None:
    blocks = CODE_BLOCK.findall(completion)
    return blocks[-1] if blocks else None


def score_completion(completion_text: str, item: Item | HwItem, timeout: float = TIMEOUT_SECONDS) -> dict:
    """{"score": float in [0, 1], "error": str | None} for one completion on one item."""
    code = extract_code(completion_text)
    if code is None:
        return {"score": 0.0, "error": "no ```python code block"}
    weights = item.weights()
    payload = {"code": code, "weights": {k: v.tolist() for k, v in weights.items()}}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", RUNNER],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=RUNNER_ENV,
        )
    except subprocess.TimeoutExpired:
        return {"score": 0.0, "error": f"timed out after {timeout:g}s"}
    try:
        reply = json.loads(proc.stdout)
    except json.JSONDecodeError:
        tail = proc.stderr.strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
        return {"score": 0.0, "error": f"runner crashed: {tail[0]}"}
    if "fatal" in reply:
        return {"score": 0.0, "error": reply["fatal"]}
    try:
        edited = {k: np.asarray(v, dtype=np.float64) for k, v in reply["weights"].items()}
    except ValueError as exc:
        return {"score": 0.0, "error": f"ragged array: {exc}"}
    score, error = item.score(edited)
    return {"score": score, "error": error}
