"""Post-hoc engineering comparison of two fixed G1 grammar readers. No language model is involved."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import layout_challenge as layouts
import manual_reader
import numpy as np
from prompt_variants import question
from surgery_hw_prompt import DATASHEET
from transfer import THRESHOLD, encode, problems, prompt_digest

FIELD = "Robot B motor table. Index k sets the order of every per-motor block."
TABLE = DATASHEET.split("\n\n")[1]
LABEL = re.compile(r"\[k=(\d+)\] (M\d+)   gear=(\S+)   encoder=(\d+) counts per motor revolution")


def table(block):
    """Translate paired field labels to the original columns without reordering any port."""
    header, *lines = block.split("\n")
    if header != FIELD:
        raise ValueError("unknown field header")
    rows = []
    for index, (label, link) in enumerate(zip(lines[::2], lines[1::2], strict=True)):
        motor = LABEL.fullmatch(label)
        wiring = re.fullmatch(r"    -> (.+)   (.+)", link)
        if not motor or not wiring or motor[1] != str(index):
            raise ValueError("invalid motor port or wiring")
        k, name, gear, counts = motor.groups()
        rows.append(" | ".join([k, name, *wiring.groups(), gear, counts]))
    return TABLE.format(motors="\n".join(rows))


def normalize(text):
    before, tail = text.split(layouts.HOME)
    prefix, motors = before.rsplit("\n\n", 1)
    if motors.startswith("Robot B's motor ports."):
        return text  # The original reader already verifies the complete notes format.
    if motors.startswith("Robot B motor table."):
        motors = table(motors)
    homes, after = tail.split("\n\n", 1)
    rows = homes.split("\n")
    by_name = {row.partition(":")[0].strip(): row for row in rows}
    joints = re.findall(r"^\d+ \| (\w+_joint) \| ", prefix, re.MULTILINE)
    if len(rows) != len(joints) or len(by_name) != len(rows) or set(joints) != by_name.keys():
        raise ValueError("expected one named angle row per controller joint")
    ordered = "\n".join(by_name[joint] for joint in joints)
    return prefix + "\n\n" + motors + layouts.HOME + ordered + "\n\n" + after


def edit(text, weights):
    """The original reader checks every byte of the normalized manual against its own rendering."""
    result = manual_reader.edit(normalize(text), weights)
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("nonfinite edit")
    return result


def evaluate(reader, text, item):
    weights = item.weights()
    try:
        edited = reader(text, weights)
    except ValueError:
        return {"score": 0.0, "passed": False, "error": "unsupported_grammar"}
    score, error = item.score(edited, item.weights())
    if error or not 0 <= score <= 1:
        raise ValueError("invalid numerical result")
    return {"score": score, "passed": score > THRESHOLD, "error": None}


def records(items, cohort):
    for layout in ("mixed",) if cohort == "mixed" else layouts.ARMS:
        for i, item in enumerate(items):
            mixed = layout == "mixed"
            name = layouts.ARMS[i % len(layouts.ARMS)] if mixed else layout
            text = question(item, "mixed") if mixed else layouts.manual(item, layout)
            for reader, converter in (("original", manual_reader.edit), ("extended", edit)):
                yield {
                    "reader": reader,
                    "layout": name,
                    "item_id": item.item_id,
                    "content_hash": item.content_hash,
                    "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    **evaluate(converter, text, item),
                }


def counts(rows):
    return {
        "attempts": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "unsupported_grammar": sum(r["error"] == "unsupported_grammar" for r in rows),
        "mean_score": sum(r["score"] for r in rows) / len(rows),
    }


def summarize(rows):
    result = {}
    for name in ("original", "extended"):
        batch = [r for r in rows if r["reader"] == name]
        result[name] = {
            **counts(batch),
            "by_layout": {k: counts([r for r in batch if r["layout"] == k]) for k in layouts.ARMS},
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args(argv).out
    items = problems(32106)
    if items != layouts.locked_items():
        raise ValueError("hardware draw changed")
    mixed = list(records(items, "mixed"))
    full = list(records(items, "all"))
    if not all(r in full for r in mixed):
        raise ValueError("mixed results differ from the same manuals in the full comparison")
    summary = {
        "draw": 32106,
        "post_hoc": True,
        "threshold": THRESHOLD,
        "items_sha256": hashlib.sha256(encode([i.to_dict() for i in items])).hexdigest(),
        "mixed_prompts_sha256": prompt_digest(items, "mixed"),
        "all_prompts_sha256": layouts.PROMPTS_SHA256,
        "mixed": summarize(mixed),
        "all": summarize(full),
    }
    out.mkdir(parents=True, exist_ok=False)
    rows = [{"cohort": group, **r} for group, batch in (("mixed", mixed), ("all", full)) for r in batch]
    (out / "records.jsonl").write_bytes(encode(rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
