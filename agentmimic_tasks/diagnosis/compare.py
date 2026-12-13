"""Score paired diagnosis samples from answers/{base,trained}/seed{0,1,2}.jsonl.

Use the test prompts emitted by replay.py. Each line of answers holds item_id, content and finish_reason.
The report counts all three samples per case, with no best-of-three selection.
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from diagnose import cases, summary

ARMS = ("base", "trained")
SEEDS = (0, 1, 2)


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_ids(answers: list[dict], ids: set[str]) -> None:
    if len(answers) != len(ids) or {row["item_id"] for row in answers} != ids:
        raise ValueError("expected one answer per prompt, with no missing, extra or duplicate IDs")


def aggregate(runs: dict[str, list[list[dict]]]) -> dict:
    reference = [(r["item_id"], r["label"]) for r in runs["base"][0]]
    result = {"cases": len(reference), "seeds": list(SEEDS), "paired": {}}
    pooled = {}
    for arm in ARMS:
        if len(runs[arm]) != len(SEEDS):
            raise ValueError(f"incomplete seed set for {arm}")
        for run in runs[arm]:
            if [(r["item_id"], r["label"]) for r in run] != reference:
                raise ValueError("unmatched cases across runs")
        pooled[arm] = [row for run in runs[arm] for row in run]
        result[arm] = {**summary(pooled[arm]), "per_seed": [summary(run) for run in runs[arm]]}
    for metric in ("correct", "after_ok"):
        pairs = Counter((a[metric], b[metric]) for a, b in zip(pooled["base"], pooled["trained"], strict=True))
        result["paired"][metric] = {
            "both": pairs[True, True],
            "neither": pairs[False, False],
            "base_only": pairs[True, False],
            "trained_only": pairs[False, True],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("use an empty output directory")
    prompts = read_lines(args.prompts)
    ids = {row["item_id"] for row in prompts}
    if len(ids) != len(prompts) or len(prompts) != len(list(cases("test"))):
        parser.error("expected a complete set of unique test prompts")
    batches = [Path(arm) / f"seed{seed}" for arm in ARMS for seed in SEEDS]
    for name in batches:
        answers = read_lines(args.answers / name.with_suffix(".jsonl"))
        check_ids(answers, ids)
        if any("finish_reason" not in row for row in answers):
            parser.error(f"missing finish_reason in {name}")

    runs = {arm: [] for arm in ARMS}
    replay = Path(__file__).with_name("replay.py")
    for name in batches:
        path = args.out / name
        subprocess.run(
            [
                sys.executable,
                str(replay),
                "--scene",
                str(args.scene),
                "--split",
                "test",
                "--answers",
                str(args.answers / name.with_suffix(".jsonl")),
                "--out",
                str(path),
            ],
            check=True,
        )
        if read_lines(path / "prompts.jsonl") != prompts:
            raise ValueError(f"{name}: prompts differ from the held-out experiment")
        runs[name.parts[0]].append(read_lines(path / "records.jsonl"))
    (args.out / "comparison.json").write_text(json.dumps(aggregate(runs), indent=2) + "\n")


if __name__ == "__main__":
    main()
