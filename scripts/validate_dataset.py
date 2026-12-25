"""Kiểm tra tính toàn vẹn của metadata How2Sign."""

import json
from time import perf_counter

from sign_to_speech.data.manifest import load_manifest
from sign_to_speech.utils.config import (
    get_project_paths,
    load_data_config,
)
from sign_to_speech.utils.logger import get_logger


def main() -> None:
    """Đọc và xác thực toàn bộ ba tập dữ liệu."""

    start_time = perf_counter()

    paths = get_project_paths()

    config = load_data_config()

    dataset_config = config["dataset"]

    logger = get_logger(
        name="dataset_validation",
        log_dir=paths.log_dir,
        level="INFO",
    )

    manifest_dir = paths.processed_data_dir / dataset_config["manifest_dir"]

    summary_path = manifest_dir / "dataset_summary.json"

    if not summary_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy thông tin dataset: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if summary["dataset"]["name"] != dataset_config["name"]:
        raise ValueError("Tên dataset không khớp.")

    if summary["dataset"]["version"] != dataset_config["version"]:
        raise ValueError("Phiên bản dataset không khớp.")

    logger.info("=" * 65)
    logger.info("KIỂM TRA DỮ LIỆU HOW2SIGN")
    logger.info("=" * 65)

    logger.info(
        "Tên bộ dữ liệu: %s",
        dataset_config["name"],
    )

    logger.info(
        "Phiên bản: %s",
        dataset_config["version"],
    )

    logger.info(
        "Thư mục metadata: %s",
        manifest_dir,
    )

    all_ids: set[str] = set()
    all_video_ids: set[str] = set()

    total_words = 0

    for split in ("train", "val", "test"):
        split_start_time = perf_counter()

        manifest_path = manifest_dir / dataset_config["manifests"][split]

        expected_count = dataset_config["expected_samples"][split]

        expected_sha256 = summary["manifest"][split]["sha256"]

        records = load_manifest(
            manifest_path=manifest_path,
            expected_split=split,
            expected_count=expected_count,
            expected_sha256=expected_sha256,
        )

        current_ids = {record.id for record in records}

        current_video_ids = {record.source_video_id for record in records}

        overlapping_ids = all_ids & current_ids

        overlapping_videos = all_video_ids & current_video_ids

        if overlapping_ids:
            raise ValueError(f"Phát hiện {len(overlapping_ids)} ID trùng giữa các tập.")

        if overlapping_videos:
            raise ValueError(f"Phát hiện {len(overlapping_videos)} video nguồn trùng giữa các tập.")

        all_ids.update(current_ids)

        all_video_ids.update(current_video_ids)

        split_words = sum(record.word_count for record in records)

        total_words += split_words

        elapsed = perf_counter() - split_start_time

        logger.info("-" * 65)
        logger.info("Tập dữ liệu: %s", split.upper())
        logger.info("Số mẫu: %s", f"{len(records):,}")
        logger.info("ID duy nhất: %s", f"{len(current_ids):,}")
        logger.info(
            "Video nguồn: %s",
            f"{len(current_video_ids):,}",
        )
        logger.info("Tổng lượt từ: %s", f"{split_words:,}")
        logger.info("SHA-256: ĐẠT")
        logger.info("Kiểm tra bản ghi: ĐẠT")
        logger.info("Thời gian xử lý: %.3f giây", elapsed)

        # Hiển thị thông tin của một bản ghi
        sample = records[0]

        logger.info("Mã mẫu: %s", sample.id)
        logger.info("Văn bản: %s", sample.translation)
        logger.info("Độ dài metadata: %d", sample.metadata_length)

    if len(all_ids) != summary["samples"]["cleaned"]:
        raise ValueError("Tổng số mẫu không khớp.")

    if total_words != summary["text"]["total_word_occurrences"]:
        raise ValueError("Tổng số lượt từ không khớp.")

    elapsed = perf_counter() - start_time

    logger.info("=" * 65)
    logger.info("TỔNG KẾT KIỂM TRA DỮ LIỆU")
    logger.info("=" * 65)

    logger.info("Tổng số mẫu: %s", f"{len(all_ids):,}")

    logger.info(
        "Tổng số video nguồn: %s",
        f"{len(all_video_ids):,}",
    )

    logger.info(
        "Tổng số lượt từ: %s",
        f"{total_words:,}",
    )

    logger.info("Thời gian xử lý: %.3f giây", elapsed)

    logger.info("DATASET VALIDATION PASSED!")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
