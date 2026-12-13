"""The overlap check must ignore cosmetic changes and count each matching port only once."""

from dataclasses import replace

import pytest
from split_audit import motor_rows, overlap
from surgery_hw import generate
from teach_edits import source_items
from transfer import ITEM_SEED, problems


def test_relabeling_port_numbers_and_rotating_rows_does_not_hide_a_duplicate():
    robot = problems(ITEM_SEED, 1)[0].target
    reordered = replace(
        robot,
        motors=tuple(f"port {i}" for i in range(12)),
        gear=robot.gear[::-1],
        counts_per_rev=robot.counts_per_rev[::-1],
        coupling=tuple(tuple(0.91 * x for x in row) for row in robot.coupling[::-1]),
    )
    assert motor_rows(reordered) == motor_rows(robot)
    changed = replace(reordered, counts_per_rev=(777, *reordered.counts_per_rev[1:]))
    assert (motor_rows(changed) & motor_rows(robot)).total() == 11


def test_overlapping_prompts_are_rejected_even_when_the_item_ids_differ():
    example = next(item for item in generate(32101, 20) if item.network == "g1")
    alias = replace(example, item_id="alias", network_seed=example.network_seed + 1)
    with pytest.raises(ValueError, match="duplicate"):
        overlap([example], [alias])


def test_projection_on_motor_rows_reports_worst_match_and_every_case():
    train = source_items(extended=True)
    evaluation = problems(ITEM_SEED)
    report = overlap(train, evaluation)
    assert report["nearest_training_rows"] == {2: 44, 3: 16}
    assert len(report["nearest"]) == 60
    assert all(0 <= n < 12 for n in report["nearest"].values())
