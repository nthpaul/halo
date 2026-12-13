"""The four manuals must describe identical robots, with no held-out hardware reused."""

import hashlib
import re

import layout_challenge as study
import pytest
from manual_reader import parse
from prompt_variants import question
from surgery_hw import generate
from teach_edits import source_items
from transfer import encode, problems


@pytest.fixture(scope="module")
def items():
    return study.locked_items()


def test_disjoint_from_teaching_development_and_earlier_draws(items):
    train = source_items(extended=True)
    dev = [it for it in generate(32101, 400) if it.network == "g1"][:32]
    prior = [it for seed in (32103, 32104, 32105) for it in problems(seed)]
    assert (len(train), len(dev), len(prior), len(items)) == (630, 32, 180, 60)
    assert items == problems(32106)
    all_items = train + dev + prior + items
    assert len({it.item_id for it in all_items}) == len(all_items)
    assert len({it.content_hash for it in all_items}) == len(all_items)
    # The target comparison ignores the example ID, network seed and display format.
    assert len({it.target for it in all_items}) == len(all_items)
    seen = {question(it) for it in train + dev + prior}
    requests = {study.manual(it, arm) for arm in study.ARMS for it in items}
    assert len(requests) == 240 and requests.isdisjoint(seen)


def motor_table(text, headings):
    """Invert the field labels into the original columns without reading the hidden target."""
    blocks = text.split("\n\n")
    i = next(k for k, part in enumerate(blocks) if part.startswith("Robot B motor table."))
    _, *lines = blocks[i].splitlines()
    assert len(lines) == 24
    rows = []
    for port, (first, second) in enumerate(zip(lines[::2], lines[1::2], strict=True)):
        label = re.fullmatch(r"\[k=(\d+)\] (M\d+)   gear=(\S+)   encoder=(\d+) counts per motor revolution", first)
        wiring = re.fullmatch(r"    -> (.+)   (.+)", second)
        assert label and wiring
        k, name, gear, counts = label.groups()
        assert k == str(port)
        rows.append(" | ".join([k, name, *wiring.groups(), gear, counts]))
    blocks[i] = "\n".join(headings + rows)
    return "\n\n".join(blocks)


def test_every_presentation_round_trips_to_the_original(items):
    orders = set()
    for item in items:
        text = {arm: study.manual(item, arm) for arm in study.ARMS}
        original = text["standard"]
        assert original == question(item, "standard")
        assert text["notes"] == question(item, "notes")
        for arm in ("standard", "notes"):
            decoded = parse(text[arm])
            assert decoded.source == item.source and decoded.target == item.target
            assert question(decoded, "standard") == original

        header = next(b for b in original.split("\n\n") if b.startswith("Motors, in robot B"))
        assert motor_table(text["field"], header.splitlines()[:2]) == text["shuffled"]
        # Restore controller order using only the printed Robot A joint names.
        sections = text["shuffled"].split("\n\n")
        i = next(k for k, block in enumerate(sections) if block.startswith("home (rad)"))
        title, *pairs = sections[i].splitlines()
        source = re.findall(r"^\d+ \| (\w+_joint) \| ", text["shuffled"], re.MULTILINE)
        lookup = {line.split(":")[0].strip(): line for line in pairs}
        order = tuple(source.index(key) for key in lookup)
        assert len(source) == len(pairs) == len(order) == 12
        assert all(i != k for i, k in enumerate(order)) and order != tuple(range(11, -1, -1))
        orders.add(order)
        sections[i] = "\n".join([title, *(lookup[j] for j in source)])
        assert "\n\n".join(sections) == original
    assert len(orders) == len(items)


def test_lock_covers_exact_requests_and_order(items, monkeypatch):
    assert study.ARMS == ("standard", "shuffled", "notes", "field")
    rows = [
        {"item_id": it.item_id, "recipe": it.recipe, "prompt": study.manual(it, arm)}
        for arm in study.ARMS
        for it in items
    ]
    assert hashlib.sha256(encode(rows)).hexdigest() == study.PROMPTS_SHA256
    with pytest.raises(ValueError, match="unknown"):
        study.manual(items[0], "other")
    monkeypatch.setattr(study, "problems", lambda seed: items[::-1])
    with pytest.raises(ValueError, match="order"):
        study.locked_items()
