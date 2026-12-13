"""Fixed development probes for comparing training recipes. These cases are excluded from transfer.py."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from surgery_hw import generate
from transfer_eval import serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    items = [it.item_id for it in generate(32101, 400) if it.network == "g1"][:32]
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("use an empty output directory")
    here = Path(__file__).resolve().parent
    with serve(args.model, args.out / "server.log"):
        for i, (effort, limit) in enumerate((("none", 8192), ("low", 32000))):
            run = args.out / f"run{i}"
            subprocess.run(
                [
                    sys.executable,
                    str(here.parent / "retarget/eval.py"),
                    "--model",
                    args.model,
                    "--task",
                    "surgery_hw",
                    "--item_seed",
                    "32101",
                    "--n_items",
                    "400",
                    "--item_ids",
                    ",".join(items),
                    "--seed",
                    "0",
                    "--effort",
                    effort,
                    "--max_tokens",
                    str(limit),
                    "--out",
                    str(run),
                ],  # fmt: skip
                check=True,
            )
            for file in run.iterdir():
                file.rename(args.out / f"run{i}-{file.name}")
            run.rmdir()


if __name__ == "__main__":
    main()
