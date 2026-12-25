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

    for key in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l", "exact_match", "eos_rate"):
        assert metrics[key] == pytest.approx(100.0)
    assert metrics["empty_prediction_rate"] == 0.0
    assert metrics["mean_prediction_length"] == 6.0


def test_empty_predictions():

    metrics = compute_translation_metrics(
        [""],
        ["I want some water."],
        [False],
    )

    assert metrics["empty_prediction_rate"] == 100.0
    assert all(value == 0.0 for key, value in metrics.items() if key != "empty_prediction_rate")


def test_empty_prediction_can_end_with_eos():
    metrics = compute_translation_metrics(["  ", "I  agree."], ["Hello.", "I agree."], [True, True])
    assert metrics["eos_rate"] == 100.0
    assert metrics["empty_prediction_rate"] == 50.0
    assert metrics["mean_prediction_length"] == 1.0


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
