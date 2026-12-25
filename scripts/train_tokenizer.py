"""Huấn luyện SentencePiece BPE trên tập Train của How2Sign."""

import json
from time import perf_counter

import numpy as np
import sentencepiece as spm

from sign_to_speech.data.manifest import (
    calculate_sha256,
    load_manifest,
)
from sign_to_speech.preprocessing.text_normalizer import (
    TextNormalizer,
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
    """Huấn luyện và kiểm tra tokenizer."""

    start_time = perf_counter()

    paths = get_project_paths()

    data_config = load_data_config()

    config = load_tokenizer_config()

    tokenizer_config = config["tokenizer"]

    special_tokens = config["special_tokens"]

    training_config = config["training"]

    dataset_config = data_config["dataset"]

    logger = get_logger(
        name="train_tokenizer",
        log_dir=paths.log_dir,
    )

    logger.info("=" * 65)
    logger.info("HUẤN LUYỆN SENTENCEPIECE BPE")
    logger.info("=" * 65)

    # Chỉ sử dụng tập huấn luyện
    if tokenizer_config["training_split"] != "train":
        raise ValueError("Tokenizer chỉ được huấn luyện trên tập train.")

    manifest_dir = paths.processed_data_dir / dataset_config["manifest_dir"]

    summary_path = manifest_dir / "dataset_summary.json"

    with summary_path.open("r", encoding="utf-8") as file:
        dataset_summary = json.load(file)

    train_path = manifest_dir / dataset_config["manifests"]["train"]

    train_records = load_manifest(
        manifest_path=train_path,
        expected_split="train",
        expected_count=dataset_config["expected_samples"]["train"],
        expected_sha256=dataset_summary["manifest"]["train"]["sha256"],
    )

    logger.info(
        "Số mẫu huấn luyện: %s",
        f"{len(train_records):,}",
    )

    # Chuẩn hóa văn bản
    normalizer = TextNormalizer(
        unicode_normalization=data_config["text"]["unicode_normalization"],
        normalize_whitespace=data_config["text"]["normalize_whitespace"],
        preserve_case=data_config["text"]["preserve_case"],
    )

    sentences = [normalizer(record.translation) for record in train_records]

    if any(not sentence for sentence in sentences):
        raise ValueError("Phát hiện câu rỗng trong tập huấn luyện.")

    # SentencePiece áp dụng giới hạn theo số byte UTF-8
    max_sentence_bytes = max(len(sentence.encode("utf-8")) for sentence in sentences)

    if max_sentence_bytes > training_config["max_sentence_length"]:
        raise ValueError("Có câu vượt giới hạn độ dài của SentencePiece.")

    # Khởi tạo thư mục lưu mô hình
    output_dir = paths.tokenizer_dir / tokenizer_config["output_dir"]

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_prefix = output_dir / tokenizer_config["model_prefix"]

    model_path = model_prefix.with_suffix(".model")

    vocab_path = model_prefix.with_suffix(".vocab")

    summary_output_path = output_dir / "tokenizer_summary.json"

    if model_path.exists() or vocab_path.exists():
        raise FileExistsError("Tokenizer đã tồn tại. Hãy sử dụng phiên bản mới nếu cần train lại.")

    logger.info(
        "Phương pháp: %s",
        tokenizer_config["model_type"],
    )

    logger.info(
        "Kích thước từ vựng: %d",
        tokenizer_config["vocab_size"],
    )

    logger.info(
        "Thư mục đầu ra: %s",
        output_dir,
    )

    logger.info("Bắt đầu huấn luyện tokenizer...")

    # Huấn luyện trực tiếp từ danh sách câu trong RAM
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=str(model_prefix),
        model_type=tokenizer_config["model_type"],
        vocab_size=tokenizer_config["vocab_size"],
        character_coverage=tokenizer_config["character_coverage"],
        **special_tokens,
        **training_config,
    )

    logger.info("Hoàn thành huấn luyện SentencePiece.")

    # Tải lại tokenizer vừa huấn luyện
    tokenizer = SentencePieceTokenizer(model_path)

    if tokenizer.vocab_size != tokenizer_config["vocab_size"]:
        raise ValueError("Kích thước từ vựng không khớp.")

    for token_name in ("pad_id", "unk_id", "bos_id", "eos_id"):
        actual_id = getattr(tokenizer, token_name)

        expected_id = special_tokens[token_name]

        if actual_id != expected_id:
            raise ValueError(f"ID của {token_name} không khớp.")

    logger.info("=" * 65)
    logger.info("KIỂM TRA TOKENIZER")
    logger.info("=" * 65)

    logger.info("Vocabulary size: %d", tokenizer.vocab_size)
    logger.info("PAD ID: %d", tokenizer.pad_id)
    logger.info("UNK ID: %d", tokenizer.unk_id)
    logger.info("BOS ID: %d", tokenizer.bos_id)
    logger.info("EOS ID: %d", tokenizer.eos_id)

    # Kiểm tra toàn bộ tập huấn luyện
    lengths = []

    total_tokens = 0
    unknown_tokens = 0
    roundtrip_errors = 0

    for sentence in sentences:
        ids = tokenizer.encode(sentence)

        decoded = tokenizer.decode(ids)

        lengths.append(len(ids))

        # Không tính BOS và EOS vào tỷ lệ token chưa biết
        total_tokens += len(ids) - 2

        unknown_tokens += ids.count(tokenizer.unk_id)

        if decoded != sentence:
            roundtrip_errors += 1

    lengths_array = np.asarray(lengths)

    max_target_length = data_config["text"]["max_target_length"]

    # Decoder input và label ngắn hơn chuỗi BOS/EOS một token
    decoder_lengths = lengths_array - 1

    exceeding = int(np.sum(decoder_lengths > max_target_length))

    coverage = float(np.mean(decoder_lengths <= max_target_length) * 100)

    unknown_rate = unknown_tokens / max(total_tokens, 1) * 100

    logger.info("Tổng token nội dung: %s", f"{total_tokens:,}")

    logger.info("Số token chưa biết: %d", unknown_tokens)

    logger.info("Tỷ lệ UNK: %.6f%%", unknown_rate)

    logger.info(
        "Số câu giải mã khác bản gốc: %d",
        roundtrip_errors,
    )

    logger.info("=" * 65)
    logger.info("THỐNG KÊ ĐỘ DÀI TOKEN BAO GỒM BOS VÀ EOS")
    logger.info("=" * 65)

    logger.info("Nhỏ nhất: %d", lengths_array.min())

    logger.info("Trung bình: %.2f", lengths_array.mean())

    logger.info("Trung vị: %.2f", np.median(lengths_array))

    logger.info("P90: %.2f", np.percentile(lengths_array, 90))

    logger.info("P95: %.2f", np.percentile(lengths_array, 95))

    logger.info("P99: %.2f", np.percentile(lengths_array, 99))

    logger.info("Lớn nhất: %d", lengths_array.max())

    logger.info(
        "Giới hạn độ dài Decoder: %d",
        max_target_length,
    )

    logger.info("Số mẫu vượt giới hạn: %d", exceeding)

    logger.info("Độ bao phủ: %.4f%%", coverage)

    # Kiểm tra một số ví dụ thực tế
    logger.info("=" * 65)
    logger.info("VÍ DỤ MÃ HÓA VÀ GIẢI MÃ")
    logger.info("=" * 65)

    for sentence in sentences[:3]:
        ids = tokenizer.encode(sentence)

        pieces = tokenizer.encode_as_pieces(sentence)

        decoded = tokenizer.decode(ids)

        logger.info("Câu gốc: %s", sentence)
        logger.info("Các từ con: %s", pieces)
        logger.info("Token IDs: %s", ids)
        logger.info("Giải mã: %s", decoded)
        logger.info("Số token: %d", len(ids))

        logger.info("-" * 65)

    elapsed = perf_counter() - start_time

    # Lưu thông tin tokenizer
    tokenizer_summary = {
        "tokenizer": tokenizer_config,
        "special_tokens": special_tokens,
        "training": training_config,
        "encoding": config["encoding"],
        "dataset_version": dataset_config["version"],
        "sentencepiece_version": spm.__version__,
        "training_samples": len(sentences),
        "train_manifest_sha256": calculate_sha256(train_path),
        "model_sha256": calculate_sha256(model_path),
        "vocab_sha256": calculate_sha256(vocab_path),
        "total_content_tokens": total_tokens,
        "unknown_tokens": unknown_tokens,
        "unknown_rate_percent": unknown_rate,
        "roundtrip_errors": roundtrip_errors,
        "token_lengths": {
            "min": int(lengths_array.min()),
            "mean": float(lengths_array.mean()),
            "median": float(np.median(lengths_array)),
            "p90": float(np.percentile(lengths_array, 90)),
            "p95": float(np.percentile(lengths_array, 95)),
            "p99": float(np.percentile(lengths_array, 99)),
            "max": int(lengths_array.max()),
        },
        "decoder_max_length": max_target_length,
        "exceeding_samples": exceeding,
        "coverage_percent": coverage,
        "elapsed_seconds": round(elapsed, 3),
    }

    with summary_output_path.open("w", encoding="utf-8") as file:
        json.dump(
            tokenizer_summary,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info("=" * 65)
    logger.info("Mô hình: %s", model_path)
    logger.info("Từ vựng: %s", vocab_path)
    logger.info("Thống kê: %s", summary_output_path)
    logger.info("Thời gian xử lý: %.3f giây", elapsed)

    if unknown_tokens or roundtrip_errors:
        logger.warning("Cần kiểm tra các trường hợp UNK hoặc giải mã khác bản gốc.")

    logger.info("TOKENIZER TRAINING COMPLETED!")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
