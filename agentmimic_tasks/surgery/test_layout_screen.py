"""The mixed-format task and the development-only choice of checkpoint use different draws."""

import hashlib
from contextlib import contextmanager

import layout_challenge as challenge
import layout_screen
import pytest
from prompt_variants import VARIANTS, question
from transfer import problems, read_rows


def test_balanced_assignment_on_locked_and_new_draws():
    assert "mixed" in VARIANTS
    for seed in (32106, 32107):
        items = problems(seed)
        for index, item in enumerate(items):
            assigned = challenge.ARMS[index % 4]
            assert challenge.presentation(item.item_id) == assigned
            assert question(item, "mixed") == challenge.manual(item, assigned)


def test_screen_uses_both_models_with_all_cases_and_keeps_the_incumbent_on_ties(tmp_path, monkeypatch):
    cases = layout_screen.development()
    assert len(cases) == 32
    assert layout_screen.FORMATS == ("standard", "shuffled", "notes")
    assert all(it.item_id.startswith("surgery-hw-s32101-") for it in cases)
    calls = []

    @contextmanager
    def serve(model, logfile):
        yield

    def sample(model, prompts, seed, max_tokens):
        assert seed == 0 and max_tokens == 4096
        calls.append((model, prompts))
        return [
            {
                "model": model,
                "item_id": p["item_id"],
                "recipe": p["recipe"],
                "seed": 0,
                "request_seed": i,
                "prompt_sha256": hashlib.sha256(p["prompt"].encode()).hexdigest(),
                "content": "ok",
                "completion_tokens": 10,
                "finish_reason": "stop",
            }
            for i, p in enumerate(prompts)
        ]

    def score(rows, items, directory):
        for i, _ in enumerate(rows):
            yield {"score": 1.0 if i < 25 else 0.0, "error": "invalid" if i >= 25 else None}

    monkeypatch.setattr(layout_screen, "serve", serve)
    monkeypatch.setattr(layout_screen, "sample", sample)
    monkeypatch.setattr(layout_screen, "score", score)
    report = layout_screen.run(["old", "new"], tmp_path)
    assert [r[0] for r in calls] == ["old", "new"] and calls[0][1] == calls[1][1]
    assert len(calls[0][1]) == 96
    assert report["selected"] == "table"
    assert report["table"]["passed"] == report["lookup"]["passed"] == 75
    rows = read_rows(tmp_path / "trials.jsonl")
    assert all("content" not in r for r in rows)
    assert layout_screen.recount(rows) == report
    rows[-1].update(score=1.0, error=None)
    assert layout_screen.recount(rows)["selected"] == "lookup"
    rows[0]["prompt_sha256"] = "incorrect"
    with pytest.raises(ValueError):
        layout_screen.recount(rows)
    with pytest.raises(ValueError):
        layout_screen.recount(rows[1:])
