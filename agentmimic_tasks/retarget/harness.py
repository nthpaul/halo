"""Score model completions: extract the last python block, run it in an isolated subprocess, score its outputs.

python harness.py --items items.jsonl --completions completions.jsonl --out scores.jsonl
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from items import Item, load_jsonl
from score import sample_poses, score_outputs

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 60.0
# One BLAS thread per answer, so its run time does not depend on how many answers are scored at once.
RUNNER_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
CODE_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL)
# Runs under `python3 -I`. The import allow-list only keeps honest answers honest; it is NOT a security sandbox
# (Python offers none in-process). Untrusted completions belong in a container with no network and a memory cap.
RUNNER = r"""
import builtins, json, math, sys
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
scope = {"__name__": "__candidate__", "__builtins__": builtins}
try:
    exec(compile(payload["code"], "<completion>", "exec"), scope)
except BaseException as exc:
    out.write(json.dumps({"fatal": f"code failed to load: {type(exc).__name__}: {exc}"}))
    sys.exit(0)
fn = scope.get("retarget")
if not callable(fn):
    out.write(json.dumps({"fatal": "no callable retarget defined"}))
    sys.exit(0)

def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (bool, str)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return repr(value)

results = []
for pose in payload["poses"]:
    try:
        value = fn(dict(pose))
        results.append({"ok": plain(value)} if isinstance(value, dict) else {"not_dict": type(value).__name__})
    except Exception as exc:
        results.append({"error": f"{type(exc).__name__}: {exc}"})
out.write(json.dumps({"results": results}))
"""


def extract_code(completion: str) -> str | None:
    """The last ```python block of a completion, or None."""
    blocks = CODE_BLOCK.findall(completion)
    return blocks[-1] if blocks else None


def score_completion(
    completion_text: str, item: Item, n_poses: int = 256, seed: int = 0, timeout: float = TIMEOUT_SECONDS
) -> dict:
    """{"score": float in [0, 1], "error": str | None} for one completion on one item."""
    code = extract_code(completion_text)
    if code is None:
        return {"score": 0.0, "error": "no ```python code block"}
    q_src = sample_poses(item, n_poses, seed)
    names = item.source.joint_names
    poses = [dict(zip(names, map(float, row), strict=True)) for row in q_src]
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", RUNNER],
            input=json.dumps({"code": code, "poses": poses}),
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
    results = reply["results"]
    if wrong := next((r["not_dict"] for r in results if "not_dict" in r), None):
        return {"score": 0.0, "error": f"retarget returned {wrong}, not dict"}
    outputs = [r["error"] if "error" in r else r["ok"] for r in results]
    result = score_outputs(item, q_src, outputs)
    return {"score": result.score, "error": result.error}


def _score_row(args: tuple[dict, Item, int, int]) -> dict:
    row, item, n_poses, seed = args
    return {"item_id": row["item_id"], **score_completion(row["completion"], item, n_poses, seed)}


def score_jsonl(
    items: list[Item], completions_path: Path, workers: int = 8, n_poses: int = 256, seed: int = 0
) -> list[dict]:
    """Score every {item_id, completion} row of a JSONL file in a process pool, in input order."""
    by_id = {it.item_id: it for it in items}
    rows = [json.loads(line) for line in completions_path.read_text().splitlines() if line.strip()]
    missing = sorted({r["item_id"] for r in rows} - set(by_id))
    if missing:
        raise KeyError(f"completions name unknown item_ids {missing[:5]}; pass the items file they were made from")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_score_row, [(r, by_id[r["item_id"]], n_poses, seed) for r in rows]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--completions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    results = score_jsonl(load_jsonl(args.items), args.completions, args.workers)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in results))
    print(f"mean score {np.mean([r['score'] for r in results]):.4f} over {len(results)} completions")  # noqa: T201


if __name__ == "__main__":
    main()
