"""Kiểm thử module đọc metadata How2Sign."""

import hashlib
import json
from pathlib import Path

import pytest

from sign_to_speech.data.manifest import (
    ManifestRecord,
    calculate_sha256,
    load_manifest,
)


@pytest.fixture
def sample_record() -> dict:
    """Tạo một bản ghi giả lập phục vụ kiểm thử."""

    return {
        "id": "sample_001",
        "split": "train",
        "source_video_id": "video_001",
        "i3d_path": "i3d/train/sample_001.npy",
        "mediapipe_path": "mediapipe/train/sample_001.npy",
        "translation": "Hello world.",
        "metadata_length": 120,
        "metadata_offset": 0,
        "word_count": 2,
        "char_count": 12,
        "topic": 1,
    }


def write_manifest(
    path: Path,
    records: list[dict],
) -> None:
    """Tạo tệp JSONL tạm phục vụ kiểm thử."""

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def test_create_manifest_record(sample_record: dict) -> None:
    """Kiểm tra khởi tạo một bản ghi hợp lệ."""

    record = ManifestRecord.from_dict(sample_record)

    assert record.id == "sample_001"
    assert record.split == "train"
    assert record.translation == "Hello world."
    assert record.metadata_length == 120


def test_missing_field(sample_record: dict) -> None:
    """Kiểm tra trường dữ liệu bị thiếu."""

    del sample_record["translation"]

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


def test_empty_translation(sample_record: dict) -> None:
    """Kiểm tra văn bản rỗng."""

    sample_record["translation"] = "  "

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


def test_invalid_string_type(sample_record: dict) -> None:
    """Kiểm tra trường chuỗi có kiểu dữ liệu sai."""

    sample_record["id"] = 123

    with pytest.raises(TypeError):
        ManifestRecord.from_dict(sample_record)


def test_invalid_integer_type(sample_record: dict) -> None:
    """Kiểm tra trường số nguyên có kiểu dữ liệu sai."""

    sample_record["metadata_length"] = "120"

    with pytest.raises(TypeError):
        ManifestRecord.from_dict(sample_record)


def test_invalid_split(sample_record: dict) -> None:
    """Kiểm tra tên tập dữ liệu không hợp lệ."""

    sample_record["split"] = "unknown"

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


@pytest.mark.parametrize("length", [0, -1, -100])
def test_invalid_length(
    sample_record: dict,
    length: int,
) -> None:
    """Kiểm tra độ dài chuỗi không hợp lệ."""

    sample_record["metadata_length"] = length

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


def test_invalid_word_count(sample_record: dict) -> None:
    """Kiểm tra số từ không hợp lệ."""

    sample_record["word_count"] = 0

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


def test_invalid_character_count(sample_record: dict) -> None:
    """Kiểm tra số ký tự không khớp."""

    sample_record["char_count"] = 999

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


@pytest.mark.parametrize(
    "invalid_path",
    [
        "/data/sample_001.npy",
        "C:/data/sample_001.npy",
        "../data/sample_001.npy",
        "data/sample_001.txt",
        "data/different_id.npy",
        "data\\sample_001.npy",
    ],
)
def test_invalid_feature_path(
    sample_record: dict,
    invalid_path: str,
) -> None:
    """Kiểm tra các đường dẫn đặc trưng không hợp lệ."""

    sample_record["i3d_path"] = invalid_path

    with pytest.raises(ValueError):
        ManifestRecord.from_dict(sample_record)


def test_resolve_feature_paths(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra khôi phục đường dẫn đặc trưng."""

    record = ManifestRecord.from_dict(sample_record)

    assert record.get_i3d_path(tmp_path) == (tmp_path / "i3d/train/sample_001.npy")

    assert record.get_mediapipe_path(tmp_path) == (tmp_path / "mediapipe/train/sample_001.npy")


def test_load_manifest(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra đọc tệp JSONL hợp lệ."""

    path = tmp_path / "train.jsonl"

    write_manifest(path, [sample_record])

    records = load_manifest(
        path,
        expected_split="train",
        expected_count=1,
    )

    assert len(records) == 1
    assert records[0].id == "sample_001"


def test_duplicate_id(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra phát hiện ID trùng lặp."""

    path = tmp_path / "train.jsonl"

    write_manifest(
        path,
        [sample_record, sample_record],
    )

    with pytest.raises(ValueError):
        load_manifest(path)


def test_missing_manifest(tmp_path: Path) -> None:
    """Kiểm tra tệp manifest không tồn tại."""

    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "missing.jsonl")


def test_empty_manifest(tmp_path: Path) -> None:
    """Kiểm tra manifest rỗng."""

    path = tmp_path / "empty.jsonl"

    path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_manifest(path)


def test_invalid_json(tmp_path: Path) -> None:
    """Kiểm tra cú pháp JSON không hợp lệ."""

    path = tmp_path / "invalid.jsonl"

    path.write_text(
        "{invalid json}",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dòng 1"):
        load_manifest(path)


def test_wrong_split(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra bản ghi thuộc sai tập dữ liệu."""

    path = tmp_path / "val.jsonl"

    write_manifest(path, [sample_record])

    with pytest.raises(ValueError):
        load_manifest(
            path,
            expected_split="val",
        )


def test_wrong_expected_count(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra số lượng bản ghi không khớp."""

    path = tmp_path / "train.jsonl"

    write_manifest(path, [sample_record])

    with pytest.raises(ValueError):
        load_manifest(
            path,
            expected_count=100,
        )


def test_calculate_sha256(tmp_path: Path) -> None:
    """Kiểm tra tính mã SHA-256."""

    path = tmp_path / "sample.txt"

    content = b"How2Sign"

    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert calculate_sha256(path) == expected


def test_missing_hash_file(tmp_path: Path) -> None:
    """Kiểm tra tính mã cho tệp không tồn tại."""

    with pytest.raises(FileNotFoundError):
        calculate_sha256(tmp_path / "missing.jsonl")


def test_invalid_checksum(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra phát hiện mã SHA-256 không khớp."""

    path = tmp_path / "train.jsonl"

    write_manifest(path, [sample_record])

    with pytest.raises(ValueError):
        load_manifest(
            path,
            expected_sha256="0" * 64,
        )


def test_valid_checksum(
    tmp_path: Path,
    sample_record: dict,
) -> None:
    """Kiểm tra đọc manifest có SHA-256 hợp lệ."""

    path = tmp_path / "train.jsonl"

    write_manifest(path, [sample_record])

    checksum = calculate_sha256(path)

    records = load_manifest(
        path,
        expected_sha256=checksum,
    )

    assert len(records) == 1
