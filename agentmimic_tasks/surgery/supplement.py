"""Sample one pinned model across all frozen secondary tasks, or pair it offline with the historical base.

Regenerate inputs with the original secondary protocol, preserving file bytes and directory names below.
For fresh two-model comparisons use secondary.py for each group. Diagnosis and IFEval still need CPU grading.
"""

import argparse
import hashlib
import json
import logging
import re
from contextlib import nullcontext
from pathlib import Path

from secondary import collect, finish, load_cases
from transfer import RUN_SEEDS
from transfer_eval import BASE_MODEL, BASE_REVISION, serve

GROUPS = {"secondary": "secondary-inputs", "math": "math-inputs", "instructions/result": "instruction-inputs"}
# Concatenate lowercase file digests in group, task and then seed order.
INPUTS_SHA256 = "460aa8641f44b668c305bfd25a38b6a9a7e7a15985d1bc5496a3077df4b280b9"
BASE_SHA256 = "ee6b9d28a619d53e6ee91852185bcf259efea7ad7bd37dbb55746b05836e12f7"


def aggregate(digests):
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def run(out, inputs, model, revision, combine=None, base=None):
    if (combine is None) != (base is None) or (base is not None and len(base) != len(GROUPS)):
        raise ValueError("supply --combine and all three --base paths together")
    if not model or model == BASE_MODEL or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected a separate model and pinned revision")
    groups = {
        name: load_cases(inputs / source, remaining_math=name == "math", instructions=name == "instructions/result")
        for name, source in GROUPS.items()
    }
    hashes = {
        f"{name}/{task}": section["sha256"]
        for name, (_, summary) in groups.items()
        for task, section in summary.items()
    }
    if aggregate(hashes.values()) != INPUTS_SHA256:
        raise ValueError("wrong frozen inputs")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("use a new output directory")
    receipt = {
        "model": model,
        "revision": revision,
        "baseline": None,
        "inputs_sha256": hashes,
        "seeds": list(RUN_SEEDS),
        "max_tokens": 4096,
        "effort": "low",
        "temperature": 1.0,
    }
    results = {}
    with serve(model, out / "trained.log", revision) if combine is None else nullcontext():
        for i, (name, (cases, summary)) in enumerate(groups.items()):
            baseline = None
            if combine is not None:
                baseline = collect(out / name, cases, summary, "base", BASE_MODEL, BASE_REVISION, archive=base[i])
            archive = combine / name if combine is not None else None
            trained = collect(out / name, cases, summary, "trained", model, revision, archive=archive)
            results[name] = summary, trained, baseline

    def files(arm):
        return {
            f"{task}/{arm}/seed{s}.jsonl": hashlib.sha256(
                (out / task / arm / f"seed{s}.jsonl").read_bytes()
            ).hexdigest()
            for task in hashes
            for s in RUN_SEEDS
        }

    receipt["answers_sha256"] = files("trained")
    if combine is not None:
        if receipt != json.loads((combine / "summary.json").read_text()):
            raise ValueError("trained responses do not match the sampling receipt")
        receipts = files("base")
        if aggregate(receipts.values()) != BASE_SHA256:
            raise ValueError("saved baseline differs from the frozen runs")
        receipt.update(baseline="archived", base_model=BASE_MODEL, base_revision=BASE_REVISION, base_sha256=receipts)
    for name, result in results.items():
        finish(out / name, *result)
    (out / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--combine", type=Path, help="offline only, directory produced by a prior sampling run")
    parser.add_argument(
        "--base", nargs=3, type=Path, metavar=("INITIAL", "MATH", "IFEVAL"), help="historical run roots"
    )
    args = parser.parse_args()
    run(args.out, args.inputs, args.model, args.model_revision, args.combine, args.base)
