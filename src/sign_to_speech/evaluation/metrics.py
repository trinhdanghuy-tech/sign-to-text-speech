"""Các chỉ số đánh giá chất lượng dịch ngôn ngữ ký hiệu."""

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU


def normalize_metric_text(text: str) -> str:
    """Chuẩn hóa khoảng trắng phục vụ Exact Match."""

    return " ".join(text.split())


def compute_translation_metrics(
    predictions: list[str],
    references: list[str],
    eos_flags: list[bool],
) -> dict[str, float]:
    """Đánh giá các câu do mô hình tự sinh.

    Độ dài trung bình tính theo từ, các chỉ số còn lại trên thang 0–100.
    """

    if not predictions:
        raise ValueError("Predictions must not be empty.")

    if not (len(predictions) == len(references) == len(eos_flags)):
        raise ValueError("Predictions, references and EOS flags must match.")

    metrics = {}

    # Corpus BLEU từ 1 đến 4
    for order in range(1, 5):
        bleu = BLEU(
            lowercase=False,
            tokenize="13a",
            smooth_method="exp",
            max_ngram_order=order,
            effective_order=False,
        )

        score = bleu.corpus_score(
            predictions,
            [references],
        )

        metrics[f"bleu_{order}"] = float(score.score)

    # ROUGE-L F1
    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=False,
    )

    rouge_scores = [
        scorer.score(reference, prediction)["rougeL"].fmeasure
        for reference, prediction in zip(
            references,
            predictions,
            strict=True,
        )
    ]

    metrics["rouge_l"] = 100.0 * sum(rouge_scores) / len(rouge_scores)

    # Exact Match
    exact_matches = sum(
        normalize_metric_text(prediction) == normalize_metric_text(reference)
        for prediction, reference in zip(
            predictions,
            references,
            strict=True,
        )
    )

    metrics["exact_match"] = 100.0 * exact_matches / len(predictions)

    # Tỷ lệ sinh được EOS
    metrics["eos_rate"] = 100.0 * sum(eos_flags) / len(eos_flags)

    # Tính cả câu rỗng để phản ánh trường hợp mô hình sinh EOS ngay từ đầu.
    empty_count = sum(not prediction.strip() for prediction in predictions)
    metrics["empty_prediction_rate"] = 100.0 * empty_count / len(predictions)
    metrics["mean_prediction_length"] = sum(
        len(prediction.split()) for prediction in predictions
    ) / len(predictions)

    return metrics
