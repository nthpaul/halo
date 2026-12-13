"""Run the controller-transfer evaluation on one H200 in Halo's Inkling vLLM image.

python3 agentmimic_tasks/surgery/transfer_eval.py MODEL [--item-seed 32103] [--seeds 0 1 2]
Use --baseline BASE_MODEL to run both models sequentially on the same GPU and report paired differences.
Use a disposable, unprivileged container with no credentials. The scorer runs generated Python.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from inkling_client import ask
from prompt_variants import VARIANTS, question
from transfer import ITEM_SEED, MAX_TOKENS, RUN_SEEDS, compare, encode, problems, prompt_digest, score_batch, summarize

logger = logging.getLogger(__name__)
URL = "http://127.0.0.1:8000/v1"
BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
BASE_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"


@contextmanager
def serve(model: str, logfile: Path, revision: str | None = None):
    """Start an isolated process group and verify which checkpoint answers on port 8000."""
    command = [
        "vllm", "serve", model, "--host", "127.0.0.1", "--port", "8000",
        "--gpu-memory-utilization", "0.90", "--moe-backend", "triton", "--quantization", "inkling2",
        "--max-model-len", "40960", "--reasoning-parser", "inkling", "--enable-prefix-caching",
    ]  # fmt: skip
    if model == BASE_MODEL:
        revision = BASE_REVISION
    if revision is not None:
        command.extend(["--revision", revision, "--tokenizer-revision", revision])
    start = time.monotonic()
    with logfile.open("x") as log:
        server = subprocess.Popen(
            command,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"},
        )
        try:
            while server.poll() is None and time.monotonic() - start < 1500:
                try:
                    with urllib.request.urlopen(f"{URL}/models", timeout=5) as response:
                        if model not in [m["id"] for m in json.load(response)["data"]]:
                            raise RuntimeError("unexpected model on port 8000")
                    break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(5)
            else:
                raise RuntimeError(f"could not start vLLM: {logfile.read_text()[-3000:]}")
            logger.info("Loaded %s in %.1fs", model, time.monotonic() - start)
            yield
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def sample(model: str, prompts: list[dict], seed: int, max_tokens: int, effort: str = "low") -> list[dict]:
    args = argparse.Namespace(
        max_tokens=max_tokens, temperature=1.0, effort=effort, request_timeout=1800, api_key="EMPTY"
    )
    with ThreadPoolExecutor(64) as pool:
        futures = [
            pool.submit(ask, URL, model, p["prompt"], args, seed * 1_000_003 + i) for i, p in enumerate(prompts)
        ]
        return [
            {
                "item_id": p["item_id"],
                "recipe": p.get("recipe"),
                "model": model,
                "seed": seed,
                "request_seed": seed * 1_000_003 + i,
                "prompt_sha256": hashlib.sha256(p["prompt"].encode()).hexdigest(),
                **future.result(),
            }
            for i, (p, future) in enumerate(zip(prompts, futures, strict=True))
        ]


def generate_arm(model: str, items: list, seeds: list[int], out: Path, variant: str):
    prompts = [{"item_id": it.item_id, "recipe": it.recipe, "prompt": question(it, variant)} for it in items]
    for seed in seeds:
        directory = out / f"seed{seed}"
        directory.mkdir()
        start = time.monotonic()
        rows = sample(model, prompts, seed, MAX_TOKENS)
        elapsed = time.monotonic() - start
        (directory / "raw.jsonl").write_bytes(encode(rows))
        timing = {
            "model": model,
            "seed": seed,
            "seconds": elapsed,
            "prompts_sha256": prompt_digest(items, variant),
            "temperature": 1.0,
            "reasoning_effort": "low",
            "max_tokens": MAX_TOKENS,
        }
        logger.info("%s", json.dumps(timing))
        (directory / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        yield seed, rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--model-revision", help="full Hugging Face commit for the trained model and tokenizer")
    parser.add_argument("--baseline")
    parser.add_argument("--variant", choices=VARIANTS, default="standard")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(RUN_SEEDS))
    parser.add_argument("--item-seed", type=int, default=ITEM_SEED)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--prompts-sha256", help="verify a previously generated prompt manifest before loading models")
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("sampling seeds must be distinct and nonnegative")
    if args.model == args.baseline:
        parser.error("the two checkpoints must differ")
    if args.model_revision is not None and (
        args.model == BASE_MODEL or not re.fullmatch("[a-f0-9]{40}", args.model_revision)
    ):
        parser.error("expected a full commit for the trained model")
    items = problems(args.item_seed)
    digest = prompt_digest(items, args.variant)
    if args.prompts_sha256 and digest != args.prompts_sha256:
        parser.error("rendered prompts differ from the requested manifest")
    logger.info("Prompt digest %s. Base revision %s", digest, BASE_REVISION)
    out = args.out or Path(tempfile.mkdtemp(prefix="controller-transfer-"))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("output directory must be empty")
    logger.info("Output in %s", out.resolve())
    (out / "items.jsonl").write_bytes(encode([it.to_dict() for it in items]))
    arms = [(args.baseline, out / "base"), (args.model, out / "trained")] if args.baseline else [(args.model, out)]
    for model, arm in arms:
        arm.mkdir(exist_ok=True)
        revision = args.model_revision if model == args.model else None
        if model == BASE_MODEL:
            revision = BASE_REVISION
        logger.info("Serving %s at %s", model, revision or "default revision")
        with serve(model, arm / "server.log", revision):
            batches = list(generate_arm(model, items, args.seeds, arm, args.variant))
        all_results = []
        for seed, rows in batches:
            edits = out / "weights" / arm.name / f"seed{seed}" if args.baseline else None
            all_results.extend(
                score_batch(rows, items, seed, model, arm / f"seed{seed}", edits=edits, variant=args.variant)
            )
        result = {
            "model": model,
            "revision": revision,
            "variant": args.variant,
            "prompts_sha256": digest,
            **summarize(all_results),
        }
        (arm / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.baseline:
        identities = {"base": args.baseline, "trained": args.model}
        result = compare(out, items, tuple(args.seeds), expected_models=identities, variant=args.variant)
        (out / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
