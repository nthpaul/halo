"""General-skills regression check: GSM8K test problems, scored by exact final answer.

Rows come from the Hugging Face datasets-server (openai/gsm8k, main, test); generate(seed, n) takes n problems
starting at offset seed * n modulo the split, so the same seed always gives the same problems.
"""

import json
import re
import urllib.request
from dataclasses import dataclass

ROWS_URL = "https://datasets-server.huggingface.co/rows?dataset=openai/gsm8k&config=main&split=test&offset={offset}&length={length}"
SPLIT_SIZE = 1319
PAGE = 100
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
TEMPLATE = """\
Solve this problem. End your answer with a final line of the form "Answer: <number>".

{question}"""


@dataclass(frozen=True)
class GsmItem:
    item_id: str
    question: str
    answer: str
    recipe: str = "gsm8k"

    def to_dict(self) -> dict:
        return {"item_id": self.item_id, "question": self.question, "answer": self.answer, "recipe": self.recipe}

    @staticmethod
    def from_dict(d: dict) -> "GsmItem":
        return GsmItem(d["item_id"], d["question"], d["answer"], d.get("recipe", "gsm8k"))


def _fetch(offset: int, length: int) -> list[dict]:
    with urllib.request.urlopen(ROWS_URL.format(offset=offset, length=length), timeout=60) as response:
        return [row["row"] for row in json.load(response)["rows"]]


def generate(seed: int, n: int) -> list[GsmItem]:
    start = (seed * n) % SPLIT_SIZE
    indices = [(start + i) % SPLIT_SIZE for i in range(n)]
    rows: dict[int, dict] = {}
    for page in sorted({i // PAGE for i in indices}):
        for k, row in enumerate(_fetch(page * PAGE, PAGE)):
            rows[page * PAGE + k] = row
    return [
        GsmItem(f"gsm8k-test-{i:04d}", rows[i]["question"], rows[i]["answer"].split("####")[-1].strip())
        for i in indices
    ]


def render(item: GsmItem) -> str:
    return TEMPLATE.format(question=item.question)


def _number(text: str) -> float | None:
    found = NUMBER.findall(text.replace("$", ""))
    return float(found[-1].replace(",", "")) if found else None


def score_completion(completion_text: str, item: GsmItem) -> dict:
    tail = completion_text.rsplit("Answer:", 1)[-1] if "Answer:" in completion_text else completion_text[-200:]
    got, want = _number(tail), _number(item.answer)
    if got is None:
        return {"score": 0.0, "error": "no number in the answer"}
    return {"score": float(abs(got - want) < 1e-6), "error": None}
