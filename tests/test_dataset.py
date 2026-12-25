"""Kiểm thử PyTorch Dataset của How2Sign."""

from dataclasses import replace

import pytest
import torch

from sign_to_speech.data.dataset import (
    How2SignDataset,
    SignSample,
)


def test_dataset_length(pipeline_dataset) -> None:
    """Kiểm tra số lượng mẫu."""

    assert len(pipeline_dataset) == 5

    assert pipeline_dataset.original_size == 5

    assert pipeline_dataset.excluded_count == 0


def test_dataset_split(pipeline_dataset) -> None:
    """Kiểm tra tên tập dữ liệu."""

    assert pipeline_dataset.split == "train"


def test_get_sample(pipeline_dataset) -> None:
    """Kiểm tra đọc một mẫu dữ liệu."""

    sample = pipeline_dataset[0]

    assert isinstance(sample, SignSample)

    assert sample.sample_id == "sample_000"

    assert sample.translation == "Hello world."

    assert sample.features.shape == (17, 1024)


def test_feature_dtype(pipeline_dataset) -> None:
    """Kiểm tra kiểu dữ liệu đặc trưng."""

    sample = pipeline_dataset[0]

    assert sample.features.dtype == torch.float32


def test_token_dtype(pipeline_dataset) -> None:
    """Kiểm tra kiểu dữ liệu token."""

    sample = pipeline_dataset[0]

    assert sample.token_ids.dtype == torch.long


def test_special_tokens(pipeline_dataset) -> None:
    """Kiểm tra BOS và EOS."""

    sample = pipeline_dataset[0]

    assert sample.token_ids[0].item() == pipeline_dataset.bos_id

    assert sample.token_ids[-1].item() == pipeline_dataset.eos_id


def test_feature_downsampling(pipeline_dataset) -> None:
    """Kiểm tra lấy mẫu chuỗi dài."""

    sample = pipeline_dataset[4]

    assert sample.features.shape == (512, 1024)


def test_source_lengths(pipeline_dataset) -> None:
    """Kiểm tra độ dài nguồn ước lượng."""

    lengths = pipeline_dataset.get_source_lengths()

    assert lengths == [17, 90, 120, 337, 512]


def test_target_lengths(pipeline_dataset) -> None:
    """Kiểm tra độ dài Decoder."""

    lengths = pipeline_dataset.get_target_lengths()

    assert len(lengths) == 5

    for index, length in enumerate(lengths):
        assert length == (len(pipeline_dataset.encoded_targets[index]) - 1)


def test_invalid_index(pipeline_dataset) -> None:
    """Kiểm tra chỉ số vượt giới hạn."""

    with pytest.raises(IndexError):
        _ = pipeline_dataset[100]


def test_empty_dataset(
    tmp_path,
    pipeline_tokenizer,
    pipeline_processor,
) -> None:
    """Kiểm tra danh sách dữ liệu rỗng."""

    with pytest.raises(ValueError):
        How2SignDataset(
            records=[],
            dataset_root=tmp_path,
            tokenizer=pipeline_tokenizer,
            feature_processor=pipeline_processor,
        )


def test_mixed_splits(
    tmp_path,
    pipeline_records,
    pipeline_tokenizer,
    pipeline_processor,
) -> None:
    """Kiểm tra trộn nhiều tập dữ liệu."""

    records = list(pipeline_records)

    records[0] = replace(
        records[0],
        split="val",
    )

    with pytest.raises(ValueError):
        How2SignDataset(
            records=records,
            dataset_root=tmp_path,
            tokenizer=pipeline_tokenizer,
            feature_processor=pipeline_processor,
        )


def test_training_length_filter(
    tmp_path,
    pipeline_records,
    pipeline_tokenizer,
    pipeline_processor,
) -> None:
    """Kiểm tra loại mẫu huấn luyện vượt độ dài."""

    long_text = "Hello world. " * 200

    records = list(pipeline_records)

    records[0] = replace(
        records[0],
        translation=long_text,
        char_count=len(long_text),
        word_count=len(long_text.split()),
    )

    dataset = How2SignDataset(
        records=records,
        dataset_root=tmp_path,
        tokenizer=pipeline_tokenizer,
        feature_processor=pipeline_processor,
        max_target_length=128,
    )

    assert dataset.original_size == 5
    assert len(dataset) == 4
    assert dataset.excluded_count == 1
    assert dataset.excluded_ids == ["sample_000"]


def test_validation_preserves_long_targets(
    tmp_path,
    pipeline_records,
    pipeline_tokenizer,
    pipeline_processor,
) -> None:
    """Kiểm tra bảo toàn câu tham chiếu của tập xác thực."""

    records = [replace(record, split="val") for record in pipeline_records]

    dataset = How2SignDataset(
        records=records,
        dataset_root=tmp_path,
        tokenizer=pipeline_tokenizer,
        feature_processor=pipeline_processor,
        max_target_length=1,
    )

    assert len(dataset) == 5
    assert dataset.excluded_count == 0


def test_lazy_loading(
    tmp_path,
    pipeline_records,
    pipeline_tokenizer,
    pipeline_processor,
) -> None:
    """Kiểm tra đặc trưng chỉ được đọc khi truy cập mẫu."""

    dataset = How2SignDataset(
        records=pipeline_records,
        dataset_root=tmp_path / "missing_directory",
        tokenizer=pipeline_tokenizer,
        feature_processor=pipeline_processor,
    )

    assert len(dataset) == 5

    with pytest.raises(FileNotFoundError):
        _ = dataset[0]


def test_dataset_repr(pipeline_dataset) -> None:
    """Kiểm tra hiển thị thông tin Dataset."""

    result = repr(pipeline_dataset)

    assert "How2SignDataset" in result
    assert "train" in result
    assert "usable_samples=5" in result
