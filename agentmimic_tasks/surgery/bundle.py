"""Package the evaluation for use on an unmodified Halo checkout. Files are stored as readable source."""

import argparse
import hashlib
import logging
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    "answer_sandbox",
    "inkling_client",
    "layout_challenge",
    "prompt_variants",
    "surgery_harness",
    "surgery_hw",
    "surgery_hw_prompt",
    "surgery_prompt",
    "surgery_task",
    "teach_edits",
    "transfer",
    "transfer_eval",
)
SOURCE = (
    "APACHE-2.0.txt",
    "agentmimic_tasks/controller/LICENSE.txt",
    "agentmimic_tasks/controller/g1_policy_weights.npz",
    *(f"agentmimic_tasks/surgery/{name}.py" for name in MODULES),
)


def build_bundle(path: Path) -> str:
    """Fix order, timestamps and file modes so independently built archives match byte for byte."""
    with ZipFile(path, "x") as archive:
        for name in SOURCE:
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    logging.info("%s  %s", build_bundle(args.path), args.path)
