"""The short-budget check uses a fresh sample and the same scorer as the main comparison."""

import hashlib
from contextlib import contextmanager

import budget_eval as budget
import pytest
from transfer import ITEM_SEED, RUN_SEEDS, check_batch, encode, problems, prompt_digest, read_rows
from transfer_eval import BASE_MODEL, BASE_REVISION


def test_budget_items_are_new_and_prompt_order_is_locked():
    items = budget.locked_items()
    assert len(items) == len(problems(ITEM_SEED)) == 60
    assert not {it.item_id for it in items}.intersection(it.item_id for it in problems(ITEM_SEED))
    assert prompt_digest(items) == "4ee11d7f9b1f65e4d2046398c3e41d8494a57ba4354aed53450857e428d9fdf4"
    assert prompt_digest(items, "example") == "1b28607227d07ceca59a2e0dc0104dd2c11ef21ae6f6268561b2afbc141ffa30"


def test_budget_arms_share_limits_include_truncations_and_score_failures(tmp_path, monkeypatch):
    calls, loads = [], []

    @contextmanager
    def serve(model, logfile, revision):
        loads.append((model, revision))
        yield

    def sample(model, prompts, seed, max_tokens, effort="low"):
        calls.append((model, len(prompts), seed, max_tokens, effort))
        return [
            {
                "model": model,
                "seed": seed,
                "request_seed": seed * 1_000_003 + i,
                "item_id": p["item_id"],
                "recipe": p["recipe"],
                "prompt_sha256": hashlib.sha256(p["prompt"].encode()).hexdigest(),
                "content": "",
                "finish_reason": "length",
                "completion_tokens": max_tokens,
            }
            for i, p in enumerate(prompts)
        ]

    def score(rows, items, seed, model, out, **kwargs):
        check_batch(rows, items, seed, model, scored=False, variant=kwargs["variant"])
        measured = [{**r, "score": 0, "error": "missing"} for r in rows]
        (out / "answers.jsonl").write_bytes(encode(measured))
        return measured

    monkeypatch.setattr(budget, "serve", serve)
    monkeypatch.setattr(budget, "sample", sample)
    monkeypatch.setattr(budget, "score_batch", score)
    sha = "2" * 40
    report = budget.run("our/model", sha, tmp_path)
    assert loads == [(BASE_MODEL, BASE_REVISION), ("our/model", sha)]
    assert calls == [(m, 60, s, 4096, "low") for m in (BASE_MODEL, BASE_MODEL, "our/model") for s in RUN_SEEDS]
    assert len(read_rows(tmp_path / "items.jsonl")) == 60
    for name in ("base", "example", "trained"):
        assert report[name]["truncated"] == report[name]["errors"] == report[name]["answers"] == 180
        assert report[name]["passed"] == 0
    assert report["pass_rate"]["delta"] == 0
    with pytest.raises(ValueError, match="empty"):
        budget.run("our/model", sha, tmp_path)


@pytest.mark.parametrize("model, sha", [(BASE_MODEL, "2" * 40), ("custom", "main")])
def test_require_different_pinned_model(tmp_path, model, sha):
    with pytest.raises(ValueError, match="pinned"):
        budget.run(model, sha, tmp_path)
