"""LoRA SFT of Inkling-2-Mini with Halo on one Modal H200, then a streaming merge into a servable checkpoint.

Training runs Halo's own `scripts/training/sft.py` from the 1.3.1 Hopper image (its Halo lives at /workspace) on a
YAML config; the merge runs `merge_peft_adapters.py --streaming`, which folds the attention adapter into the release
shard by shard and leaves the packed NVFP4 experts as stored, so vLLM serves the result like the base.

    modal run agentmimic_tasks/modal_train.py --config <yaml> --data <train.jsonl> --name <run name>
"""

import logging
import subprocess
from pathlib import Path

import modal

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
RUNS = Path("/mnt/halo")

app = modal.App("inkling-train")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )  # fmt: skip
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(command: list[str], log_path: Path) -> int:
    """Run `command` from Halo's checkout, teeing output to `log_path` on the volume."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in process.stdout:
            log.write(line)
            if "Loading weights" not in line:
                logger.info("%s", line.rstrip())
        return process.wait()


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=6 * 3600)
def train(config_yaml: str, data_jsonl: str, name: str) -> int:
    subprocess.run(["df", "-h", str(RUNS)], check=True)
    subprocess.run(["free", "-h"], check=True)
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu", "--format=csv"], check=True)
    if (RUNS / "checkpoints" / name).exists():
        raise FileExistsError(f"checkpoint directory already exists: {name}")
    for sub in ("tmp", "data", "configs", "checkpoints", "logs"):
        (RUNS / sub).mkdir(parents=True, exist_ok=True)
    data_path = RUNS / "data" / f"{name}.jsonl"
    data_path.write_text(data_jsonl)
    config_path = RUNS / "configs" / f"{name}.yaml"
    config_path.write_text(
        config_yaml.replace("${DATA}", str(data_path)).replace("${OUT}", str(RUNS / "checkpoints" / name))
    )
    code = _run(["python", "scripts/training/sft.py", str(config_path)], RUNS / "logs" / f"{name}-train.log")
    volume.commit()
    return code


@app.function(image=image, cpu=8, memory=65536, volumes={"/mnt/halo": volume}, timeout=2 * 3600)
def merge(name: str, adapter_subdir: str = "") -> int:
    """Merge `adapter_subdir` of the run, or its last checkpoint-N when `adapter_subdir` is empty."""
    run_dir = RUNS / "checkpoints" / name
    if not adapter_subdir:
        adapter_subdir = max((d.name for d in run_dir.glob("checkpoint-*")), key=lambda n: int(n.split("-")[1]))
    adapter_dir = run_dir / adapter_subdir
    logger.info("merging %s", adapter_dir)
    output_dir = RUNS / "checkpoints" / f"{name}-merged"
    command = [
        "python", "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", str(adapter_dir), "--output_dir", str(output_dir), "--streaming",
    ]  # fmt: skip
    code = _run(command, RUNS / "logs" / f"{name}-merge.log")
    volume.commit()
    return code


@app.local_entrypoint()
def main(config: str, data: str, name: str, adapter_subdir: str = "", skip_train: bool = False) -> None:
    if not skip_train:
        code = train.remote(Path(config).read_text(), Path(data).read_text(), name)
        if code != 0:
            raise SystemExit(f"training exited {code}; log: /mnt/halo/logs/{name}-train.log on halo-runs")
    code = merge.remote(name, adapter_subdir)
    if code != 0:
        raise SystemExit(f"merge exited {code}; log: /mnt/halo/logs/{name}-merge.log on halo-runs")
    logger.info("merged checkpoint: /mnt/halo/checkpoints/%s-merged on volume halo-runs", name)
