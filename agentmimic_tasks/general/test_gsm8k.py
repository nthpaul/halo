"""Answer extraction for the GSM8K regression check (no network)."""

from gsm8k import GsmItem, score_completion

ITEM = GsmItem("gsm8k-test-0000", "q", "1,234")


def test_final_answer_line_is_scored():
    assert score_completion("work... 12 apples\nAnswer: 1,234", ITEM)["score"] == 1.0
    assert score_completion("Answer: $1234.00", ITEM)["score"] == 1.0
    assert score_completion("Answer: 1235", ITEM)["score"] == 0.0


def test_missing_number_is_an_error():
    assert score_completion("Answer: unsure", ITEM)["error"] == "no number in the answer"
