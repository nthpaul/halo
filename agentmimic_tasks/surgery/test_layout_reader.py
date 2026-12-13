"""Exercise the two new datasheet formats using development hardware only."""

import layout_challenge as layouts
import layout_reader as reader
import manual_reader
import numpy as np
import pytest
from surgery_hw import generate

DEV = [item for item in generate(1000, 16) if item.network == "g1"]


@pytest.mark.parametrize("layout", ["shuffled", "field"])
@pytest.mark.parametrize("family", ["g1_real:direct", "g1_real:linkage"])
def test_recover_original_edit_by_printed_name(layout, family, monkeypatch):
    item = next(i for i in DEV if i.recipe == family)
    text = layouts.manual(item, layout)
    expected = manual_reader.edit(layouts.manual(item, "standard"), item.weights())

    def forbidden(*_):
        pytest.fail("the reader requested a dataset key or permutation")

    monkeypatch.setattr(layouts, "presentation", forbidden)
    monkeypatch.setattr(layouts, "_shuffled", forbidden)
    with pytest.raises(ValueError):
        manual_reader.edit(text, item.weights())
    actual = reader.edit(text, item.weights())
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_malformed_field_labels_and_joint_lists_are_refused():
    item = DEV[0]
    text = layouts.manual(item, "field")
    before, tail = text.split(layouts.HOME)
    rows, after = tail.split("\n\n", 1)
    names = rows.splitlines()
    for bad in (
        text.replace("counts per motor revolution", "counts per joint revolution", 1),
        text.replace("home (rad)", "home (deg)", 1),
        text.replace("[k=1]", "[k=0]", 1),
        text.replace("    -> ", "    => ", 1),
        text.replace("Robot B motor table.", "Unknown motor table.", 1),
        before + layouts.HOME + "\n".join([names[1], *names[1:]]) + "\n\n" + after,
        before + layouts.HOME + rows + "\n" + names[0] + "\n\n" + after,
    ):
        assert bad != text
        with pytest.raises(ValueError):
            reader.edit(bad, item.weights())


def test_evaluate_keeps_grammar_rejections_and_gives_reader_only_text_and_weights():
    item = DEV[0]
    text = layouts.manual(item, "field")

    def spy(question, weights):
        assert question == text
        assert weights.keys() == item.weights().keys()
        return manual_reader.edit(question, weights)

    assert reader.evaluate(spy, text, item) == {"score": 0.0, "passed": False, "error": "unsupported_grammar"}
    assert reader.evaluate(reader.edit, text, item)["passed"]
