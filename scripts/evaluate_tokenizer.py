"""Đánh giá tokenizer trên tập huấn luyện và xác thực."""

import json
from time import perf_counter

import numpy as np

from sign_to_speech.data.manifest import (
    calculate_sha256,
    load_manifest,
)
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)
from sign_to_speech.utils.config import (
    get_project_paths,
    load_data_config,
    load_tokenizer_config,
)
from sign_to_speech.utils.logger import get_logger


def main() -> None:
    """Đánh giá độ dài token và khả năng giải mã."""

    start_time = perf_counter()

    paths = get_project_paths()

    data_config = load_data_config()

    tokenizer_config = load_tokenizer_config()

    dataset_config = data_config["dataset"]

    logger = get_logger(
        name="evaluate_tokenizer",
        log_dir=paths.log_dir,
    )

    manifest_dir = paths.processed_data_dir / dataset_config["manifest_dir"]

    tokenizer_dir = paths.tokenizer_dir / tokenizer_config["tokenizer"]["output_dir"]

    model_prefix = tokenizer_config["tokenizer"]["model_prefix"]

    model_path = tokenizer_dir / f"{model_prefix}.model"

    summary_path = tokenizer_dir / "tokenizer_summary.json"

    with summary_path.open("r", encoding="utf-8") as file:
        tokenizer_summary = json.load(file)

    with (manifest_dir / "dataset_summary.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        dataset_summary = json.load(file)

    # Xác thực phiên bản tokenizer
    if calculate_sha256(model_path) != tokenizer_summary["model_sha256"]:
        raise ValueError("SHA-256 của tokenizer không khớp.")

    if tokenizer_summary["train_manifest_sha256"] != dataset_summary["manifest"]["train"]["sha256"]:
        raise ValueError("Tokenizer được huấn luyện từ phiên bản dữ liệu khác.")

    tokenizer = SentencePieceTokenizer(model_path)

    max_target_length = data_config["text"]["max_target_length"]

    metrics_dir = paths.metrics_dir / "tokenizer"

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    logger.info("=" * 65)
    logger.info("ĐÁNH GIÁ SENTENCEPIECE BPE")
    logger.info("=" * 65)

    logger.info("Vocabulary size: %d", len(tokenizer))

    logger.info(
        "Giới hạn độ dài Decoder: %d",
        max_target_length,
    )

    for split in ("train", "val"):
        manifest_path = manifest_dir / dataset_config["manifests"][split]

        records = load_manifest(
            manifest_path=manifest_path,
            expected_split=split,
            expected_count=dataset_config["expected_samples"][split],
            expected_sha256=dataset_summary["manifest"][split]["sha256"],
        )

        token_lengths = []

        decoder_lengths = []

        unknown_tokens = 0
        content_tokens = 0

        roundtrip_errors = []

        exceeding_ids = []

        for record in records:
            text = record.translation

            ids = tokenizer.encode(text)

            decoded = tokenizer.decode(ids)

            token_length = len(ids)

            decoder_length = token_length - 1

            token_lengths.append(token_length)

            decoder_lengths.append(decoder_length)

            content_tokens += token_length - 2

            unknown_tokens += ids.count(tokenizer.unk_id)

            if decoded != text:
                roundtrip_errors.append(
                    {
                        "id": record.id,
                        "original": text,
                        "decoded": decoded,
                    }
                )

            if decoder_length > max_target_length:
                exceeding_ids.append(record.id)

        lengths = np.asarray(token_lengths)

        decoder_array = np.asarray(decoder_lengths)

        coverage = float(np.mean(decoder_array <= max_target_length) * 100)

        unknown_rate = unknown_tokens / max(content_tokens, 1) * 100

        split_metrics = {
            "samples": len(records),
            "content_tokens": content_tokens,
            "unknown_tokens": unknown_tokens,
            "unknown_rate_percent": unknown_rate,
            "roundtrip_errors": len(roundtrip_errors),
            "token_length_min": int(lengths.min()),
            "token_length_mean": float(lengths.mean()),
            "token_length_median": float(np.median(lengths)),
            "token_length_p95": float(np.percentile(lengths, 95)),
            "token_length_p99": float(np.percentile(lengths, 99)),
            "token_length_max": int(lengths.max()),
            "decoder_length_max": int(decoder_array.max()),
            "max_target_length": max_target_length,
            "exceeding_samples": len(exceeding_ids),
            "coverage_percent": coverage,
        }

        results[split] = split_metrics

        logger.info("=" * 65)
        logger.info("TẬP %s", split.upper())
        logger.info("=" * 65)

        for key, value in split_metrics.items():
            if isinstance(value, float):
                logger.info("%s: %.6f", key, value)
            else:
                logger.info("%s: %s", key, value)

        # Lưu những mẫu vượt giới hạn
        with (metrics_dir / f"{split}_exceeding_ids.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                exceeding_ids,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # Lưu những câu giải mã khác bản gốc
        with (metrics_dir / f"{split}_roundtrip_errors.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                roundtrip_errors,
                file,
                ensure_ascii=False,
                indent=4,
            )

    metrics_path = metrics_dir / "tokenizer_evaluation.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4,
        )

    elapsed = perf_counter() - start_time

    logger.info("=" * 65)
    logger.info("Đã lưu kết quả tại: %s", metrics_path)
    logger.info("Thời gian đánh giá: %.3f giây", elapsed)
    logger.info("TOKENIZER EVALUATION COMPLETED!")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
