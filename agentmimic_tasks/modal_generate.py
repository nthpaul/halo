"""Sample answers from a Hugging Face checkpoint on one Modal H200, inside Halo's Hopper image.

No rollout engine serves Inkling-2-Mini, so this runs transformers' `generate` directly. Input is a JSONL
file of `{"id", "messages", "reasoning_effort"?}` rows; output is one JSONL row per sample with the raw
completion, its token count, whether it stopped on EOS, and timings.

    modal run agentmimic_tasks/modal_generate.py --prompts <in.jsonl> --out <out.jsonl> --samples 3
"""

import json
import logging
import time
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"

app = modal.App("inkling-generate")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

with image.imports():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer


@app.cls(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=3600, scaledown_window=120)
class Generator:
    model_id: str = modal.parameter(default=DEFAULT_MODEL)

    @modal.enter()
    def load(self) -> None:
        start = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=torch.bfloat16, device_map="cuda"
        )
        self.model.eval()
        volume.commit()
        self.load_seconds = time.monotonic() - start
        logger.info(
            "loaded %s in %.0fs, %.1f GiB allocated",
            self.model_id,
            self.load_seconds,
            torch.cuda.memory_allocated() / 2**30,
        )

    @modal.method()
    def generate(
        self, rows: list[dict], samples: int, max_new_tokens: int, temperature: float, seed: int
    ) -> list[dict]:
        eos_id = self.model.generation_config.eos_token_id
        prompts = [
            self.tokenizer.apply_chat_template(
                row["messages"],
                add_generation_prompt=True,
                tokenize=False,
                reasoning_effort=row.get("reasoning_effort", "low"),
            )
            for row in rows
            for _ in range(samples)
        ]
        batch = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.manual_seed(seed)
        start = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(
                **batch, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, eos_token_id=eos_id
            )
        seconds = time.monotonic() - start
        new_tokens = out[:, batch["input_ids"].shape[1] :]
        results = []
        for i, tokens in enumerate(new_tokens):
            kept = tokens[tokens != self.tokenizer.pad_token_id]
            row = rows[i // samples]
            results.append(
                {
                    "id": row["id"],
                    "sample": i % samples,
                    "reasoning_effort": row.get("reasoning_effort", "low"),
                    "completion": self.tokenizer.decode(kept, skip_special_tokens=False),
                    "completion_tokens": len(kept),
                    "stopped_on_eos": bool((kept == eos_id).any()),
                }
            )
        total = sum(r["completion_tokens"] for r in results)
        logger.info("batch of %d: %d tokens in %.0fs (%.0f tok/s)", len(prompts), total, seconds, total / seconds)
        for r in results:
            r["batch_seconds"] = round(seconds, 1)
            r["load_seconds"] = round(self.load_seconds, 1)
        return results


@app.local_entrypoint()
def main(
    prompts: str,
    out: str,
    samples: int = 1,
    max_new_tokens: int = 2048,
    temperature: float = 1.0,
    seed: int = 0,
    model_id: str = DEFAULT_MODEL,
) -> None:
    rows = [json.loads(line) for line in Path(prompts).read_text().splitlines() if line.strip()]
    results = Generator(model_id=model_id).generate.remote(rows, samples, max_new_tokens, temperature, seed)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in results))
    logger.info("wrote %d samples to %s", len(results), out)


@app.local_entrypoint()
def speed(
    out: str,
    prompts: str = "agentmimic_tasks/smoke_prompts.jsonl",
    prompt_id: str = "pendulum",
    batch_sizes: str = "8,32,64,128",
    max_new_tokens: int = 256,
) -> None:
    """Time one prompt at each batch size in one container; pick a prompt that thinks past `max_new_tokens`."""
    row = next(
        json.loads(line) for line in Path(prompts).read_text().splitlines() if json.loads(line)["id"] == prompt_id
    )
    generator = Generator()
    lines = []
    for batch in (int(b) for b in batch_sizes.split(",")):
        results = generator.generate.remote([row], batch, max_new_tokens, 1.0, 0)
        tokens = sum(r["completion_tokens"] for r in results)
        seconds = results[0]["batch_seconds"]
        lines.append(
            {
                "batch": batch,
                "max_new_tokens": max_new_tokens,
                "tokens": tokens,
                "finished_early": sum(r["stopped_on_eos"] for r in results),
                "seconds": seconds,
                "tok_per_s": round(tokens / seconds, 1),
                "tok_per_s_per_answer": round(tokens / seconds / batch, 2),
            }
        )
        logger.info("%s", lines[-1])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("".join(json.dumps(line) + "\n" for line in lines))
