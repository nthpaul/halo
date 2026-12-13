"""Prepare matched secondary checks before serving a model.

Read GSM8K and ARC from their public test splits. The structured-output probe is a small synthetic
interface test. It checks the submitted JSON, without connecting to any service or executing a tool.
"""

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

import gsm8k

ARC_URL = "https://datasets-server.huggingface.co/rows?dataset=allenai/ai2_arc&config=ARC-Challenge&split=test&offset=0&length=100"
TOOL_PROMPT = """Choose one operation for the request. Return exactly one JSON object with keys "name" and "arguments".
Use these calls:
- check_stock(sku: string, warehouse: string)
- reserve(sku: string, quantity: integer, warehouse: string)
- cancel_reservation(reservation_id: string)
- move_stock(sku: string, quantity: integer, source: string, destination: string)
Do not add keys, explanations or markdown. Preserve identifiers exactly.

Request: {question}"""


def science_items(rows: list[dict]) -> list[dict]:
    items = []
    for example in rows:
        row = example["row"]
        question = row["question"]
        choices = row["choices"]
        options = "\n".join(f"{k}. {v}" for k, v in zip(choices["label"], choices["text"], strict=True))
        if row["answerKey"] not in choices["label"]:
            raise ValueError("missing correct option")
        items.append(
            {
                "item_id": "arc-" + row["id"],
                "prompt": f"Choose the best answer. Reply with the option label only.\n\n{question}\n{options}",
                "answer": row["answerKey"],
            }
        )
    return items


def tool_items() -> list[dict]:
    rng = random.Random(4931)
    items = []
    for i in range(60):
        sku = f"P-{rng.randrange(10000):04d}"
        rid = f"R-{rng.randrange(100000):05d}"
        qty = rng.randint(1, 12)
        a, b = rng.sample(["Lima", "Seoul", "Baku", "Lagos", "Perth", "Riga"], 2)
        question, name, args = [
            (
                f"Before reserving {qty} of {sku}, just check how many we have in {a}.",
                "check_stock",
                {"sku": sku, "warehouse": a},
            ),
            (
                f"Set aside {qty} units of {sku} in {b}. No need to move them from {a}.",
                "reserve",
                {"sku": sku, "quantity": qty, "warehouse": b},
            ),
            (
                f"Release my hold {rid} on {qty} units of {sku} at {b}.",
                "cancel_reservation",
                {"reservation_id": rid},
            ),
            (
                f"The {a} team needs {qty} units of {sku} moved there from {b}. Transfer them.",
                "move_stock",
                {"sku": sku, "quantity": qty, "source": b, "destination": a},
            ),
        ][i % 4]
        items.append(
            {
                "item_id": f"json-{i:04d}",
                "prompt": TOOL_PROMPT.format(question=question),
                "answer": {"name": name, "arguments": args},
            }
        )
    return items


def matches(task: str, item: dict, text: str) -> bool:
    if task == "math":
        problem = gsm8k.GsmItem(item["item_id"], item["prompt"], item["answer"])
        return bool(gsm8k.score_completion(text, problem)["score"])
    if task == "science":
        return re.fullmatch(re.escape(item["answer"]) + r"\.?", text.strip()) is not None
    if task != "tools":
        raise ValueError(task)
    try:
        answer = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return False
    return json.dumps(answer, sort_keys=True) == json.dumps(item["answer"], sort_keys=True)


def prepare(out: Path) -> None:
    math = [{"item_id": it.item_id, "prompt": gsm8k.render(it), "answer": it.answer} for it in gsm8k.generate(0, 200)]
    with urllib.request.urlopen(ARC_URL, timeout=60) as response:
        science = science_items(json.load(response)["rows"])
    tools = tool_items()
    out.mkdir(parents=True, exist_ok=True)
    for task, rows, count in (("math", math, 200), ("science", science, 100), ("tools", tools, 60)):
        if len(rows) != count or len({r["item_id"] for r in rows}) != count:
            raise ValueError(f"wrong number of distinct {task} items")
        with (out / f"{task}.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(parser.parse_args().out)
