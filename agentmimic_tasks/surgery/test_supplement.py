import hashlib
from contextlib import nullcontext

import pytest
import secondary
import supplement
from transfer import encode, read_rows

MODEL = "new"
REVISION = "a" * 40


def fake_sample(model, prompts, seed, cap):
    assert cap == 4096
    assert all(set(item) == {"prompt", "item_id"} for item in prompts)
    return [
        {
            "item_id": p["item_id"],
            "recipe": None,
            "seed": seed,
            "request_seed": seed * 1_000_003 + i,
            "prompt_sha256": hashlib.sha256(p["prompt"].encode()).hexdigest(),
            "model": model,
            "completion_tokens": 5,
            "finish_reason": "length" if seed == 2 else "stop",
            "content": "B" if model == MODEL else "A",
        }
        for i, p in enumerate(prompts)
    ]


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(secondary, "serve", lambda *a: nullcontext())
    monkeypatch.setattr(secondary, "sample", fake_sample)
    monkeypatch.setattr(secondary, "COUNTS", {"science": 2, "diagnosis": 2})
    monkeypatch.setattr(secondary.gsm8k, "SPLIT_SIZE", 202)
    monkeypatch.setattr(secondary, "PROMPTS", 2)
    bases, inputs, batches = [], [], []
    for group, tasks in zip(supplement.GROUPS, (("science", "diagnosis"), ("math",), ("instructions",)), strict=True):
        folder = tmp_path / supplement.GROUPS[group]
        folder.mkdir()
        for task in tasks:
            ids = ["gsm8k-test-0200", "gsm8k-test-0201"] if task == "math" else [task + "1", task + "2"]
            data = encode([{"item_id": k, "prompt": k, "answer": "B"} for k in ids])
            inputs.append(hashlib.sha256(data).hexdigest())
            (folder / f"{task}.jsonl").write_bytes(data)
        monkeypatch.setattr(secondary, "INPUT_DIGEST", inputs[-1])
        bases.append(tmp_path / "old" / group)
        secondary.run(
            bases[-1],
            folder,
            secondary.BASE_MODEL,
            MODEL,
            REVISION,
            remaining_math=group == "math",
            instructions=group == "instructions/result",
        )
        for task in tasks:
            batches.extend(
                hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((bases[-1] / task / "base").glob("*"))
            )
    monkeypatch.setattr(supplement, "INPUTS_SHA256", supplement.aggregate(inputs))
    monkeypatch.setattr(supplement, "BASE_SHA256", supplement.aggregate(batches))
    starts = []
    monkeypatch.setattr(supplement, "serve", lambda model, log, pin: starts.append((model, pin)) or nullcontext())
    new = tmp_path / "new"
    supplement.run(new, tmp_path, MODEL, REVISION)
    assert starts == [(MODEL, REVISION)]
    assert len(list(new.rglob("seed*.jsonl"))) == 12
    monkeypatch.setattr(supplement, "serve", lambda *a: pytest.fail("CPU mode started a model"))
    monkeypatch.setattr(secondary, "sample", lambda *a: pytest.fail("CPU mode requested samples"))
    return new, bases


def test_reuse_matches_original(tmp_path, saved):
    old, out = tmp_path / "old", tmp_path / "out"
    expected = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    # Only historical base files are required. Discard the old candidate entirely.
    for path in old.rglob("trained/*.jsonl"):
        path.unlink()
    for manifest in old.rglob("summary.json"):
        manifest.write_text(manifest.read_text().replace('"new"', '"previous"'))
    result = supplement.run(out, tmp_path, MODEL, REVISION, *saved)
    assert result["baseline"] == "archived"
    for relative, data in expected.items():
        assert data == (out / relative).read_bytes()


@pytest.mark.parametrize(
    "bad",
    ["item_id", "model", "seed", "request_seed", "prompt_sha256", "correct", "content"]
    + ["missing", "inputs", "revision", "flags", "extra", "trained"],
)
def test_reject_partial_or_changed(tmp_path, saved, bad):
    new, bases = saved
    path = bases[0] / "science/base/seed0.jsonl"
    if bad == "missing":
        path.unlink()
    elif bad == "inputs":
        folder = tmp_path / "secondary-inputs/science.jsonl"
        folder.write_bytes(folder.read_bytes().replace(b"science", b"Science"))
    elif bad == "extra":
        path.with_name("seed3.jsonl").touch()
    elif bad == "trained":
        file = new / "instructions/result/instructions/trained/seed1.jsonl"
        file.write_bytes(file.read_bytes().replace(b'"B"', b'"C"'))
    elif bad == "flags":
        new = None
    elif bad == "revision":
        manifest = bases[0] / "summary.json"
        manifest.write_text(manifest.read_text().replace(secondary.BASE_REVISION, "b" * 40))
    else:
        data = read_rows(path)
        data[0][bad] = True if bad == "correct" else "tampered"
        path.write_bytes(encode(data))
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        supplement.run(out, tmp_path, MODEL, REVISION, new, bases)
    assert not (out / "summary.json").exists()
