"""Kiểm thử các chỉ số đánh giá dịch."""

import pytest

from sign_to_speech.evaluation.metrics import (
    compute_translation_metrics,
    normalize_metric_text,
)


def test_normalize_metric_text():

    assert normalize_metric_text("  I   want water.  ") == "I want water."


def test_perfect_translation():

    references = [
        "I want to drink some water.",
        "Today the weather is very nice.",
    ]

    metrics = compute_translation_metrics(
        references,
        references,
        [True, True],
    )

    for value in metrics.values():
        assert value == pytest.approx(100.0)


def test_empty_predictions():

    metrics = compute_translation_metrics(
        [""],
        ["I want some water."],
        [False],
    )

    assert all(value == 0.0 for value in metrics.values())


def test_partial_translation():

    metrics = compute_translation_metrics(
        ["I want to drink water."],
        ["I want to drink some water."],
        [True],
    )

    assert 0.0 < metrics["bleu_1"] < 100.0
    assert 0.0 < metrics["rouge_l"] < 100.0
    assert metrics["exact_match"] == 0.0
    assert metrics["eos_rate"] == 100.0


def test_eos_rate():

    metrics = compute_translation_metrics(
        ["Hello.", "Goodbye."],
        ["Hello.", "Goodbye."],
        [True, False],
    )

    assert metrics["eos_rate"] == 50.0


def test_mismatched_lengths():

    with pytest.raises(ValueError):
        compute_translation_metrics(
            ["Hello."],
            ["Hello.", "Goodbye."],
            [True],
        )


def test_empty_corpus():

    with pytest.raises(ValueError):
        compute_translation_metrics(
            [],
            [],
            [],
        )
