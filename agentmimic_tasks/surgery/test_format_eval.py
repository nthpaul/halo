"""Paired manipulation of two parts of the manual, with the model and scorer held fixed."""

import hashlib
from contextlib import contextmanager

import format_eval as study
import pytest
from prompt_variants import question
from transfer import RUN_SEEDS, problems, read_rows


def test_first_60_are_fresh_and_only_two_sections_move():
    items = study.locked_items()
    assert len(items) == 60
    seen = {it.content_hash for sample in (32103, 32104) for it in problems(sample)}
    for item in items:
        assert item.content_hash not in seen
        original = question(item, "standard")
        notes = question(item, "notes")
        variants = {k: study.manual(item, k) for k in study.ARMS}
        assert variants["table"] == original
        assert variants["sentences_reversed"] == notes
        for key in ("table", "sentences"):
            parts = variants[key].split("\n\n")
            home = next(i for i, text in enumerate(parts) if text.startswith("home (rad)"))
            title, *values = parts[home].splitlines()
            assert len(values) == 12
            assert values == next(s.splitlines()[1:] for s in original.split("\n\n") if s.startswith("home (rad)"))
            parts[home] = "\n".join([title, *reversed(values)])
            assert "\n\n".join(parts) == variants[key + "_reversed"]
        with pytest.raises(ValueError):
            study.manual(item, "unknown")


def test_repeat_and_recount_use_identical_requests_without_running_code(tmp_path, monkeypatch):
    items = problems(32105)[:2]
    calls = []

    @contextmanager
    def serve(model, logfile, revision):
        assert model == "model" and revision == "b" * 40
        yield

    def sample(model, prompts, seed, limit):
        arm = next(k for k in study.ARMS if study.manual(items[0], k) == prompts[0]["prompt"])
        calls.append((seed, arm))
        assert limit == 4096
        return [
            {
                "item_id": it.item_id,
                "recipe": it.recipe,
                "seed": seed,
                "model": model,
                "request_seed": seed * 1_000_003 + i,
                "prompt_sha256": hashlib.sha256(prompt["prompt"].encode()).hexdigest(),
                "content": arm,
                "completion_tokens": 4096,
                "finish_reason": "length" if arm == "sentences" else "stop",
            }
            for i, (it, prompt) in enumerate(zip(items, prompts, strict=True))
        ]

    def score(rows, cases, directory):
        for row in rows:
            condition = row["content"]
            yield {"score": float(condition == "table"), "error": "invalid" if condition == "sentences" else None}

    monkeypatch.setattr(study, "locked_items", lambda: items)
    monkeypatch.setattr(study, "serve", serve)
    monkeypatch.setattr(study, "sample", sample)
    monkeypatch.setattr(study, "score", score)
    report = study.run("model", "b" * 40, tmp_path)
    assert calls == [(s, k) for s in RUN_SEEDS for k in study.ARMS[s:] + study.ARMS[:s]]
    assert report["arms"]["table"]["passed"] == 6
    assert report["arms"]["sentences"]["truncated"] == 6
    assert report["effects"]["reverse_in_table"]["passed"]["delta"] == -1
    assert report["effects"]["reverse_in_table"]["usable"]["delta"] == 0
    assert report["effects"]["sentences_in_order"]["usable"]["delta"] == -1
    rows = read_rows(tmp_path / "trials.jsonl")
    assert len(rows) == 24 and all("content" not in row for row in rows)
    assert study.recount(rows, items) == report
    with pytest.raises(ValueError):
        study.run("model", "b" * 40, tmp_path)
    with pytest.raises(ValueError):
        study.recount(rows[:-1], items)
    for patch in (
        {"completion_tokens": 4097},
        {"arm": "other"},
        {"score": 1.1},
        {"request_seed": -1},
        {"prompt_sha256": ""},
    ):
        with pytest.raises(ValueError):
            study.recount([{**rows[0], **patch}, *rows[1:]], items)
