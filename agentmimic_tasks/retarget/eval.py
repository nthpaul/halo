"""Score a served model on an AgentMimic task: generate items, ask an OpenAI-compatible endpoint, score each answer.

python eval.py --task retarget --base_url http://localhost:8000/v1 --model <served name> --seed 0 --out <dir>
--task is retarget (joint maps), surgery or surgery_hw (controller weight edits) or gsm8k (general-skills check); --item_seed picks the items (fresh seeds give
fresh items); --seed seeds sampling. Needs only numpy.
"""

import argparse
import json
import logging
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from harness import score_completion
from items import Item, generate
from prompt import render

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surgery"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "general"))
import gsm8k  # noqa: E402
import surgery_harness  # noqa: E402
import surgery_hw  # noqa: E402
import surgery_hw_prompt  # noqa: E402
import surgery_prompt  # noqa: E402
import surgery_task  # noqa: E402

TASKS = {
    "retarget": (generate, Item.from_dict, render, score_completion),
    "surgery": (
        surgery_task.generate,
        surgery_task.Item.from_dict,
        surgery_prompt.render,
        surgery_harness.score_completion,
    ),
    "gsm8k": (gsm8k.generate, gsm8k.GsmItem.from_dict, gsm8k.render, gsm8k.score_completion),
    "surgery_hw": (
        surgery_hw.generate,
        surgery_hw.HwItem.from_dict,
        surgery_hw_prompt.render,
        surgery_harness.score_completion,
    ),
}

EVAL_SEEDS = (1000, 1001, 1002)  # item seeds the evals use; no training item may repeat one
# Item seeds each task's training answers were sampled on; generate(seed, n) for one of them repeats training items.
TRAIN_SEEDS = {"retarget": range(2001, 2013), "surgery": range(1, 9), "surgery_hw": range(1, 9), "gsm8k": range(0)}

logger = logging.getLogger(__name__)


def _ask(base_url: str, model: str, prompt: str, args: argparse.Namespace, request_seed: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "seed": request_seed,
        "chat_template_kwargs": {"reasoning_effort": args.effort},
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key}"},
    )
    with urllib.request.urlopen(request, timeout=args.request_timeout) as response:
        data = json.load(response)
    choice = data["choices"][0]
    return {
        "content": choice["message"].get("content") or "",
        "reasoning": choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or "",
        "finish_reason": choice["finish_reason"],
        "completion_tokens": data["usage"]["completion_tokens"],
    }


def _score(job: tuple[str, str, dict]) -> dict:
    task, content, item_dict = job
    _, from_dict, _, score = TASKS[task]
    return score(content, from_dict(item_dict))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=sorted(TASKS), default="retarget")
    parser.add_argument("--base_url", default="http://localhost:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--item_seed", type=int, default=1000)
    parser.add_argument("--n_items", type=int, default=60)
    parser.add_argument("--item_ids", default="", help="answer only these generated items (comma-separated ids)")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--max_tokens", type=int, default=12000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--request_timeout", type=float, default=1800)
    parser.add_argument("--out", required=True, help="directory for answers.jsonl and summary.json")
    parser.add_argument("--skip_scoring", action="store_true", help="write the answers unscored (for training data)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_seeds = TRAIN_SEEDS[args.task]
    if args.item_seed in train_seeds and not args.skip_scoring:
        parser.error(
            f"--item_seed {args.item_seed} is one of {args.task}'s training seeds "
            f"({train_seeds.start}-{train_seeds.stop - 1}); evaluate on a seed outside them, such as {EVAL_SEEDS}"
        )

    generate_items, _, render_item, _ = TASKS[args.task]
    items = generate_items(args.item_seed, args.n_items)
    if args.item_ids:
        items = [item for item in items if item.item_id in set(args.item_ids.split(","))]
    jobs = [(item, s) for item in items for s in range(args.samples)]
    start = time.monotonic()
    with ThreadPoolExecutor(args.concurrency) as pool:
        futures = [
            pool.submit(_ask, args.base_url, args.model, render_item(item), args, args.seed * 1_000_003 + i)
            for i, (item, _) in enumerate(jobs)
        ]
        answers = [future.result() for future in futures]
    generate_seconds = time.monotonic() - start
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.skip_scoring:
        rows = [
            {"item_id": item.item_id, "recipe": item.recipe, "item_seed": args.item_seed, "sample": s, **answer}
            for (item, s), answer in zip(jobs, answers, strict=True)
        ]
        (out / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        logger.info("wrote %d unscored answers in %.0fs", len(rows), generate_seconds)
        return
    with ProcessPoolExecutor() as pool:
        scores = list(
            pool.map(
                _score,
                [(args.task, a["content"], item.to_dict()) for a, (item, _) in zip(answers, jobs, strict=True)],
            )
        )

    rows = [
        {"item_id": item.item_id, "recipe": item.recipe, "sample": s, **answer, **score}
        for (item, s), answer, score in zip(jobs, answers, scores, strict=True)
    ]
    (out / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    values = [row["score"] for row in rows]
    by_recipe: dict[str, list[float]] = {}
    for row in rows:
        by_recipe.setdefault(row["recipe"], []).append(row["score"])
    summary = {
        "task": args.task,
        "model": args.model,
        "item_seed": args.item_seed,
        "seed": args.seed,
        "n_answers": len(rows),
        "mean_score": round(statistics.fmean(values), 4),
        "stderr": round(statistics.stdev(values) / len(values) ** 0.5, 4) if len(values) > 1 else None,
        "by_recipe": {k: round(statistics.fmean(v), 4) for k, v in sorted(by_recipe.items())},
        "finished": sum(row["finish_reason"] == "stop" for row in rows),
        "no_code_block": sum(row["error"] == "no ```python code block" for row in rows),
        "refused": sum((row["error"] or "").startswith("refused: ") for row in rows),
        "mean_completion_tokens": round(statistics.fmean(row["completion_tokens"] for row in rows)),
        "generate_seconds": round(generate_seconds, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))  # noqa: T201 - the eval's result line


if __name__ == "__main__":
    main()
