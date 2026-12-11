"""Serve a Hugging Face checkpoint with Halo's Inkling 2 vLLM image on one Modal GPU, then check and time it.

Starts `vllm serve` with the flags `make up-vllm-inkling2` uses, waits for /health, then runs: the smoke prompts
(answers saved for a quality check), a throughput sweep over concurrency with fixed-length answers, and one batch of
long answers. Writes one JSONL row per check.

    modal run agentmimic_tasks/modal_vllm.py --out <out.jsonl>
"""

import asyncio
import json
import logging
import subprocess
import time
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
PORT = 8000

app = modal.App("inkling-vllm")
# Keep the image's PYTHONPATH: it loads Halo's vLLM patches (human-docs/modal.md, "Serving with vLLM").
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_dir(Path(__file__).parent / "retarget", "/opt/retarget", ignore=["__pycache__"])
    .add_local_dir(Path(__file__).parent / "surgery", "/opt/surgery", ignore=["__pycache__"])
    .add_local_dir(Path(__file__).parent / "general", "/opt/general", ignore=["__pycache__"])
    .add_local_file(
        Path(__file__).parent / "controller" / "g1_policy_weights.npz", "/opt/controller/g1_policy_weights.npz"
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

with image.imports():
    import httpx


async def _chat(client, model, messages, max_tokens, effort, ignore_eos, seed):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "seed": seed,
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    response = await client.post(f"http://localhost:{PORT}/v1/chat/completions", json=body, timeout=3600)
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    return {
        "content": choice["message"].get("content"),
        "reasoning": choice["message"].get("reasoning_content") or choice["message"].get("reasoning"),
        "finish_reason": choice["finish_reason"],
        "completion_tokens": data["usage"]["completion_tokens"],
    }


async def _batch(model, requests):
    """Send `(messages, max_tokens, effort, ignore_eos, seed)` requests at once; return results and wall seconds."""
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=512)) as client:
        start = time.monotonic()
        results = await asyncio.gather(*(_chat(client, model, *r) for r in requests))
        return results, time.monotonic() - start


def _wait_healthy(server, log_path, deadline_s):
    start = time.monotonic()
    while time.monotonic() - start < deadline_s:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited {server.returncode}:\n{Path(log_path).read_text()[-6000:]}")
        try:
            if httpx.get(f"http://localhost:{PORT}/health", timeout=5).status_code == 200:
                return time.monotonic() - start
        except httpx.HTTPError:
            pass
        time.sleep(5)
    raise RuntimeError(f"vllm serve not healthy after {deadline_s}s:\n{Path(log_path).read_text()[-6000:]}")


def _start_server(model: str, log_path: str) -> subprocess.Popen:
    """`vllm serve` with the flags `make up-vllm-inkling2` uses; output goes to `log_path`."""
    command = [
        "vllm", "serve", model,
        "--port", str(PORT),
        "--gpu-memory-utilization", "0.90",
        "--moe-backend", "triton",
        "--quantization", "inkling2",
        "--max-model-len", "40960",
        "--reasoning-parser", "inkling",
        "--enable-prefix-caching",
    ]  # fmt: skip
    with open(log_path, "w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=2700)
def serve_and_measure(model: str, prompts: list[dict], concurrencies: list[int], long_batch: int) -> list[dict]:
    log_path = "/tmp/vllm.log"
    server = _start_server(model, log_path)
    rows = []
    try:
        healthy_s = _wait_healthy(server, log_path, deadline_s=1500)
        logger.info("server healthy after %.0fs", healthy_s)
        rows.append({"check": "startup", "seconds": round(healthy_s, 1)})

        smoke = [(p["messages"], 2048, p.get("reasoning_effort", "low"), False, s) for p in prompts for s in range(3)]
        results, seconds = asyncio.run(_batch(model, smoke))
        for (p, sample), r in zip(((p, s) for p in prompts for s in range(3)), results, strict=True):
            rows.append({"check": "smoke", "id": p["id"], "sample": sample, **r})
        logger.info("smoke: %d answers in %.0fs", len(results), seconds)

        pendulum = next(p for p in prompts if p["id"] == "pendulum")
        for n in concurrencies:
            results, seconds = asyncio.run(
                _batch(model, [(pendulum["messages"], 256, "low", True, s) for s in range(n)])
            )
            tokens = sum(r["completion_tokens"] for r in results)
            rows.append({
                "check": "speed", "concurrency": n, "max_tokens": 256, "tokens": tokens,
                "seconds": round(seconds, 1), "tok_per_s": round(tokens / seconds, 1),
            })  # fmt: skip
            logger.info("%s", rows[-1])

        requests = [(pendulum["messages"], 2048, "low", True, s) for s in range(long_batch)]
        results, seconds = asyncio.run(_batch(model, requests))
        tokens = sum(r["completion_tokens"] for r in results)
        rows.append({
            "check": "long", "concurrency": long_batch, "max_tokens": 2048, "tokens": tokens,
            "seconds": round(seconds, 1), "tok_per_s": round(tokens / seconds, 1),
        })  # fmt: skip
        logger.info("%s", rows[-1])
    except Exception as error:  # noqa: BLE001 - report the server log with any failure
        rows.append({"check": "error", "error": repr(error)[:6000]})
        logger.error("%r", error)
    finally:
        server.terminate()
        rows.append({"check": "server_log_tail", "log": Path(log_path).read_text()[-8000:]})
    return rows


@app.local_entrypoint()
def main(
    out: str,
    prompts: str = "agentmimic_tasks/smoke_prompts.jsonl",
    concurrencies: str = "8,32,64,128",
    long_batch: int = 64,
    model_id: str = DEFAULT_MODEL,
) -> None:
    rows = [json.loads(line) for line in Path(prompts).read_text().splitlines() if line.strip()]
    levels = [int(n) for n in concurrencies.split(",")]
    results = serve_and_measure.remote(model_id, rows, levels, long_batch)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in results))
    logger.info("wrote %d rows to %s", len(results), out)


@app.function(image=image, gpu="H200", cpu=16, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def evaluate(model: str, runs: list[list[str]]) -> list[dict]:
    """Serve `model`, then run retarget/eval.py once per argument list in `runs`; return each run's summary."""
    log_path = "/tmp/vllm.log"
    server = _start_server(model, log_path)
    summaries = []
    try:
        logger.info("server healthy after %.0fs", _wait_healthy(server, log_path, deadline_s=1500))
        for i, extra in enumerate(runs):
            out = f"/tmp/eval-{i}"
            command = ["python3", "/opt/retarget/eval.py", "--model", model, "--out", out, *extra]
            done = subprocess.run(command, cwd="/opt/retarget", capture_output=True, text=True)
            if done.returncode != 0:
                summaries.append({"args": extra, "error": done.stderr[-4000:]})
                continue
            summary = json.loads(Path(out, "summary.json").read_text())
            answers = Path(out, "answers.jsonl").read_text()
            summaries.append({"args": extra, "summary": summary, "answers": answers})
            logger.info("%s", json.dumps(summary))
    finally:
        server.terminate()
    return summaries


@app.local_entrypoint()
def eval_main(out_dir: str, model_id: str = DEFAULT_MODEL, runs: str = "--seed 0") -> None:
    """`runs` holds argument strings for eval.py, separated by ';'."""
    arg_lists = [r.split() for r in runs.split(";") if r.strip()]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for i, result in enumerate(evaluate.remote(model_id, arg_lists)):
        if "answers" in result:
            (out / f"run{i}-answers.jsonl").write_text(result.pop("answers"))
        (out / f"run{i}-summary.json").write_text(json.dumps(result, indent=1) + "\n")
        logger.info("run %d %s: %s", i, " ".join(result["args"]), result.get("summary") or result.get("error"))


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def sample_answers(model: str, item_seed: int, n_items: int, samples: int, extra: list[str], save_as: str) -> str:
    """Serve `model` and answer generate(item_seed, n_items) `samples` times each; return the unscored answers JSONL.

    The answers are also committed to the volume at `save_as`, so a failure on another seed loses none of them.
    """
    log_path = "/tmp/vllm.log"
    server = _start_server(model, log_path)
    try:
        logger.info("server healthy after %.0fs", _wait_healthy(server, log_path, deadline_s=1500))
        out = f"/tmp/sample-{item_seed}"
        command = [
            "python3", "/opt/retarget/eval.py", "--model", model, "--out", out, "--skip_scoring",
            "--item_seed", str(item_seed), "--n_items", str(n_items), "--samples", str(samples),
            "--seed", str(item_seed), *extra,
        ]  # fmt: skip
        subprocess.run(command, cwd="/opt/retarget", check=True)
        text = Path(out, "answers.jsonl").read_text()
        Path(save_as).parent.mkdir(parents=True, exist_ok=True)
        Path(save_as).write_text(text)
        volume.commit()
        return text
    finally:
        server.terminate()


@app.function(image=image, cpu=16, memory=32768, timeout=3 * 3600)
def score_answers(answers_jsonl: str, n_items: int, task: str) -> str:
    """Score unscored answers (all from one item seed) with the harness; return them with score and error."""
    rows = [json.loads(line) for line in answers_jsonl.splitlines() if line.strip()]
    command = ["python3", "/opt/retarget/score_rows.py", "--n_items", str(n_items), "--task", task]
    done = subprocess.run(
        command, cwd="/opt/retarget", input=answers_jsonl, capture_output=True, text=True, check=True
    )
    logger.info("scored %d answers", len(rows))
    return done.stdout


@app.local_entrypoint()
def data_main(
    out_dir: str,
    item_seeds: str,
    n_items: int = 100,
    samples: int = 8,
    model_id: str = DEFAULT_MODEL,
    effort: str = "low",
    task: str = "retarget",
    max_tokens: int = 12000,
    concurrency: int = 64,
    item_ids: str = "",
) -> None:
    """Sample `samples` answers per item for each seed in `item_seeds` (comma-separated), one H200 per seed, then score.

    `item_ids` (comma-separated) keeps only those items. Each seed's answers are kept on the volume under
    samples/<out_dir name>/, and a seed that fails is logged and skipped.
    """
    seeds = [int(s) for s in item_seeds.split(",")]
    extra = [
        "--effort", effort, "--task", task, "--max_tokens", str(max_tokens), "--concurrency", str(concurrency),
        "--request_timeout", "10800", "--item_ids", item_ids,
    ]  # fmt: skip
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    calls = [
        (model_id, seed, n_items, samples, extra, f"/mnt/halo/samples/{out.name}/seed{seed}-answers.jsonl")
        for seed in seeds
    ]
    answers = list(sample_answers.starmap(calls, return_exceptions=True))
    failed = [(seed, text) for seed, text in zip(seeds, answers, strict=True) if not isinstance(text, str)]
    for seed, error in failed:
        logger.error("seed %d failed: %s", seed, error)
    done = [(seed, text) for seed, text in zip(seeds, answers, strict=True) if isinstance(text, str)]
    for seed, text in done:
        (out / f"seed{seed}-answers.jsonl").write_text(text)
    scored = list(score_answers.starmap([(text, n_items, task) for _, text in done]))
    for (seed, _), text in zip(done, scored, strict=True):
        (out / f"seed{seed}-scored.jsonl").write_text(text)
        logger.info("seed %d: %d scored answers", seed, len(text.splitlines()))


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def run_eval_script(model: str, seeds: str) -> list[dict]:
    """Run retarget/run_eval.sh exactly as a judge would, and return each seed's summary."""
    subprocess.run(["bash", "/opt/retarget/run_eval.sh", model, seeds, "/tmp/judge-eval"], check=True)
    return [json.loads(Path(f"/tmp/judge-eval/seed{seed}/summary.json").read_text()) for seed in seeds.split()]


@app.local_entrypoint()
def judge_main(model_id: str = DEFAULT_MODEL, seeds: str = "0") -> None:
    for summary in run_eval_script.remote(model_id, seeds):
        logger.info("seed %s: mean %s, finished %s", summary["seed"], summary["mean_score"], summary["finished"])
