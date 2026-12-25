"""Kiểm thử PyTorch DataLoader cho How2Sign."""

from dataclasses import replace

import pytest
import torch
from torch.utils.data import (
    DataLoader,
    RandomSampler,
    SequentialSampler,
)

from sign_to_speech.data.dataloader import create_dataloader
from sign_to_speech.data.dataset import How2SignDataset


def test_create_dataloader(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra khởi tạo DataLoader."""

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    assert isinstance(loader, DataLoader)
    assert loader.batch_size == 2
    assert loader.num_workers == 0


def test_train_shuffle(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra xáo trộn tập huấn luyện."""

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    assert isinstance(
        loader.sampler,
        RandomSampler,
    )


def test_validation_sequential(
    tmp_path,
    pipeline_records,
    pipeline_processor,
    pipeline_tokenizer,
    pipeline_config,
) -> None:
    """Kiểm tra tập xác thực không bị xáo trộn."""

    records = [replace(record, split="val") for record in pipeline_records]

    dataset = How2SignDataset(
        records=records,
        dataset_root=tmp_path,
        tokenizer=pipeline_tokenizer,
        feature_processor=pipeline_processor,
    )

    loader = create_dataloader(
        dataset,
        pipeline_config,
    )

    assert isinstance(
        loader.sampler,
        SequentialSampler,
    )


def test_number_of_batches(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra số batch khi giữ batch cuối."""

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    # 5 mẫu với batch size 2 tạo thành 3 batch
    assert len(loader) == 3


def test_drop_last(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra loại batch cuối không đủ mẫu."""

    pipeline_config["dataloader"]["drop_last_train"] = True

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    assert len(loader) == 2


def test_batch_structure(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra cấu trúc dữ liệu sau khi tạo batch."""

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    batch = next(iter(loader))

    expected_keys = {
        "sample_ids",
        "src_features",
        "src_lengths",
        "src_padding_mask",
        "tgt_input_ids",
        "tgt_labels",
        "tgt_lengths",
        "tgt_padding_mask",
        "translations",
    }

    assert set(batch) == expected_keys

    assert batch["src_features"].shape[0] == 2

    assert batch["src_features"].shape[2] == 1024

    assert batch["src_features"].dtype == torch.float32

    assert batch["tgt_input_ids"].dtype == torch.long


def test_all_samples_loaded(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra toàn bộ mẫu được đọc đúng một lần."""

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    collected_ids = []

    for batch in loader:
        collected_ids.extend(batch["sample_ids"])

    expected_ids = {record.id for record in pipeline_dataset.records}

    assert set(collected_ids) == expected_ids

    assert len(collected_ids) == len(expected_ids)


def test_reproducible_shuffle(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra thứ tự xáo trộn với cùng một seed."""

    first_loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    second_loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    first_ids = [sample_id for batch in first_loader for sample_id in batch["sample_ids"]]

    second_ids = [sample_id for batch in second_loader for sample_id in batch["sample_ids"]]

    assert first_ids == second_ids


def test_invalid_batch_size(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra batch size không hợp lệ."""

    pipeline_config["dataloader"]["batch_size"] = 0

    with pytest.raises(ValueError):
        create_dataloader(
            pipeline_dataset,
            pipeline_config,
        )


def test_invalid_num_workers(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra số worker không hợp lệ."""

    pipeline_config["dataloader"]["num_workers"] = -1

    with pytest.raises(ValueError):
        create_dataloader(
            pipeline_dataset,
            pipeline_config,
        )


def test_worker_configuration(
    pipeline_dataset,
    pipeline_config,
) -> None:
    """Kiểm tra cấu hình nhiều worker."""

    pipeline_config["dataloader"]["num_workers"] = 2

    loader = create_dataloader(
        pipeline_dataset,
        pipeline_config,
    )

    assert loader.num_workers == 2

    assert loader.prefetch_factor == 2
