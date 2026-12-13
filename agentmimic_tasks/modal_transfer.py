"""Run a paired controller evaluation with a read-only checkpoint cache and no internet.

The command inside the container is the same one used for a clean checkout. Download all outputs with
`modal volume get halo-transfer-results RUN_NAME LOCAL_DIRECTORY`. Choose a fresh run name each time.
"""

import logging
import re
import subprocess
import time
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

BASE = "thinkingmachines/Inkling-2-Mini"
SCRIPTS = Path("agentmimic_tasks")
PROMPTS = {
    "standard": "8e73951a002ea1ab57343653eb5d60685716b895bf7de0c932f27a0979dff7a2",
    "example": "81ec44ff82c0d8293e4d87288d787eacf95a3cc5ac5bdf599ab7b024f4e7d14a",
    "notes": "745d94c79e38c8c3fb31f013f674233fd071066bdd987e0a012765fdb761e25e",
    "mixed": "638f249229a1346aac4c3cdef32ba19a0a7d0e8cb9f11283db653b7de3b9086d",
}
RETENTION = ("diagnosis", "math", "science", "tools")
SUPPLEMENT = (
    *(f"secondary-inputs/{task}.jsonl" for task in RETENTION),
    "math-inputs/math.jsonl",
    "instruction-inputs/instructions.jsonl",
)
app = modal.App("halo-transfer")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "HF_HUB_OFFLINE": "1", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_dir(
        Path(__file__).parent, "/workspace/agentmimic_tasks", ignore=["__pycache__", ".pytest_cache", "**/*.pyc"]
    )
)
checkpoints = modal.Volume.from_name("halo-runs", version=2)
results = modal.Volume.from_name("halo-transfer-results", create_if_missing=True, version=2)


@app.function(
    image=image,
    volumes={"/mnt/halo": checkpoints.with_mount_options(read_only=True), "/results": results},
    gpu="H200",
    cpu=16,
    block_network=True,
    timeout=6600,
)
def evaluate(
    model: str, name: str, mode: str, input_data: dict[str, bytes], revision: str, incumbent: str = ""
) -> str:
    out = Path("/results") / name
    out.mkdir()
    for file, data in input_data.items():
        target = Path("/tmp", file)
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(data)
    if mode in {"primary", "notes", "example", "mixed"}:
        variant = "standard" if mode == "primary" else mode
        command = ["python3", str(SCRIPTS / "surgery/transfer_eval.py"), model]
        if mode != "example":
            command.extend(["--baseline", BASE])
        if mode == "mixed":
            command.extend(["--item-seed", "32106"])
        command.extend(["--variant", variant, "--prompts-sha256", PROMPTS[variant]])
        summary = out / ("result.json" if mode == "example" else "paired.json")
    elif mode == "development":
        command = ["python3", str(SCRIPTS / "surgery/development.py"), model]
        summary = out / "run1-summary.json"
    elif mode == "budget":
        command = ["python3", str(SCRIPTS / "surgery/budget_eval.py"), model]
        summary = out / "paired.json"
    elif mode in {"format", "labels"}:
        script = "format_eval.py" if mode == "format" else "joint_labels.py"
        command = ["python3", str(SCRIPTS / "surgery" / script), model]
        summary = out / "summary.json"
    elif mode == "screen":
        command = ["python3", str(SCRIPTS / "surgery/layout_screen.py"), incumbent, model]
        summary = out / "summary.json"
    elif mode == "supplement":
        command = ["python3", str(SCRIPTS / "surgery/supplement.py"), model, "--inputs", "/tmp"]
        summary = out / "summary.json"
    else:
        command = ["python3", str(SCRIPTS / "surgery/secondary.py"), model, "--baseline", BASE, "--inputs", "/tmp"]
        if mode == "math":
            command.append("--remaining-math")
        if mode == "instructions":
            command.append("--instructions")
        summary = out / "summary.json"
    if revision:
        command.extend(["--model-revision", revision])
    start = time.monotonic()
    subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv"], check=True)
    try:
        subprocess.run([*command, "--out", str(out)], cwd="/workspace", check=True)
        return summary.read_text()
    finally:
        logger.info("elapsed %.1fs", time.monotonic() - start)
        results.commit()


@app.local_entrypoint()
def main(
    model: str, name: str, mode: str = "primary", inputs: str = "", revision: str = "", incumbent: str = ""
) -> None:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("invalid run name")
    if mode not in {
        "primary",
        "development",
        "secondary",
        "notes",
        "example",
        "budget",
        "math",
        "instructions",
        "format",
        "labels",
        "screen",
        "mixed",
        "supplement",
    }:
        raise ValueError(f"unknown evaluation mode: {mode}")
    if mode in {"budget", "math", "instructions", "format", "labels", "mixed", "supplement"} and not revision:
        raise ValueError(f"the {mode} comparison requires a pinned trained model")
    if (mode == "screen") != bool(incumbent) or (mode == "screen" and revision):
        raise ValueError("screen uses --incumbent and --model with two local checkpoint paths")
    if revision and (mode == "development" or model == BASE or not re.fullmatch("[a-f0-9]{40}", revision)):
        raise ValueError("expected a trained Hub model and commit for evaluation")
    data = {}
    if mode == "supplement":
        data = {file: Path(inputs, file).read_bytes() for file in SUPPLEMENT}
    elif mode in {"secondary", "math", "instructions"}:
        for stem in RETENTION if mode == "secondary" else (mode,):
            file = Path(inputs, f"{stem}.jsonl")
            data[file.name] = file.read_bytes()
    logger.info("%s", evaluate.remote(model, name, mode, data, revision, incumbent))
