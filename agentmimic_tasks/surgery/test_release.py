"""The no-install evaluator must run outside the training checkout and use identical generation settings."""

import io
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import pytest
from bundle import build_bundle
from transfer import ITEM_SEED, problems, prompt_digest
from transfer_eval import BASE_MODEL, BASE_REVISION, sample, serve


def test_minimal_bundle_reproducible_and_standalone(tmp_path):
    archive = tmp_path / "evaluation.zip"
    copy = tmp_path / "copy.zip"
    assert build_bundle(archive) == build_bundle(copy)
    assert archive.read_bytes() == copy.read_bytes()
    with pytest.raises(FileExistsError):
        build_bundle(archive)
    with ZipFile(archive) as z:
        assert "agentmimic_tasks/controller/LICENSE.txt" in z.namelist()
        assert "APACHE-2.0.txt" in z.namelist()
        assert all(Path(name).suffix in {".txt", ".npz", ".py"} for name in z.namelist())
        z.extractall(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    script = tmp_path / "agentmimic_tasks/surgery/transfer_eval.py"
    p = subprocess.run(
        [sys.executable, "-B", str(script), "no-server", "--prompts-sha256", "wrong"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert p.returncode == 2 and "rendered prompts differ" in p.stderr, p.stderr
    command = "from transfer import problems,prompt_digest; print(prompt_digest(problems(32103)))"
    digest = subprocess.check_output([sys.executable, "-B", "-c", command], env=env, cwd=script.parent, text=True)
    assert digest.strip() == prompt_digest(problems(ITEM_SEED))
    command = "from transfer import problems,prompt_digest; print(prompt_digest(problems(32106),'mixed'))"
    mixed = subprocess.check_output([sys.executable, "-B", "-c", command], env=env, cwd=script.parent, text=True)
    assert mixed.strip() == prompt_digest(problems(32106), "mixed")


def test_request_seeds_and_no_private_content_in_transfer_rows(monkeypatch):
    inputs = [{"item_id": str(i), "prompt": f"program {i}"} for i in range(3)]

    def endpoint(request, timeout):
        payload = json.loads(request.data)
        index = payload["seed"] - 2 * 1_000_003
        assert payload == {
            "model": "local",
            "seed": 2 * 1_000_003 + index,
            "messages": [{"role": "user", "content": f"program {index}"}],
            "max_tokens": 32_000,
            "temperature": 1.0,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        }
        response = {
            "choices": [
                {"message": {"content": f"answer {index}", "reasoning_content": "discard"}, "finish_reason": "stop"}
            ],
            "usage": {"completion_tokens": 10},
        }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(urllib.request, "urlopen", endpoint)
    rows = sample("local", inputs, 2, 32_000)
    assert [r["content"] for r in rows] == ["answer 0", "answer 1", "answer 2"]
    assert all("reasoning" not in r and "discard" not in json.dumps(r) for r in rows)


@pytest.mark.parametrize(
    ("model", "revision", "pin"),
    [(BASE_MODEL, None, BASE_REVISION), ("team/model", "abcd" * 10, "abcd" * 10), ("local", None, None)],
)
def test_model_and_tokenizer_use_the_same_snapshot(monkeypatch, tmp_path, model, revision, pin):
    class Started(Exception):
        pass

    def check_command(command, **kwargs):
        assert command[:3] == ["vllm", "serve", model]
        for flag in ("--revision", "--tokenizer-revision"):
            if pin is None:
                assert flag not in command
            else:
                assert command.count(flag) == 1 and command[command.index(flag) + 1] == pin
        raise Started

    monkeypatch.setattr(subprocess, "Popen", check_command)
    with pytest.raises(Started), serve(model, tmp_path / "test.log", revision):
        pytest.fail("server shouldn't start")
