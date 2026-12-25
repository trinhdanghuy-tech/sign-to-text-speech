"""Kiểm thử Dynamic Padding và Attention Mask."""

import pytest
import torch

from sign_to_speech.data.collate import (
    SignCollator,
    create_padding_mask,
)


def test_create_padding_mask() -> None:
    """Kiểm tra giá trị padding mask."""

    lengths = torch.tensor([3, 5, 2])

    mask = create_padding_mask(
        lengths,
        max_length=5,
    )

    expected = torch.tensor(
        [
            [False, False, False, True, True],
            [False, False, False, False, False],
            [False, False, True, True, True],
        ]
    )

    assert torch.equal(mask, expected)


@pytest.mark.parametrize(
    "lengths",
    [
        torch.tensor([]),
        torch.tensor([0, 1]),
        torch.tensor([-1, 2]),
        torch.tensor([1, 6]),
        torch.tensor([[1, 2]]),
    ],
)
def test_invalid_padding_lengths(lengths) -> None:
    """Kiểm tra độ dài không hợp lệ."""

    with pytest.raises(ValueError):
        create_padding_mask(
            lengths,
            max_length=5,
        )


def test_empty_batch() -> None:
    """Kiểm tra batch rỗng."""

    collator = SignCollator()

    with pytest.raises(ValueError):
        collator([])


def test_dynamic_source_padding(
    pipeline_dataset,
) -> None:
    """Kiểm tra padding theo mẫu dài nhất."""

    collator = SignCollator()

    batch = collator(
        [
            pipeline_dataset[0],
            pipeline_dataset[1],
            pipeline_dataset[2],
        ]
    )

    assert batch["src_features"].shape == (
        3,
        120,
        1024,
    )

    assert batch["src_lengths"].tolist() == [
        17,
        90,
        120,
    ]

    assert batch["src_padding_mask"].shape == (
        3,
        120,
    )


def test_source_padding_values(
    pipeline_dataset,
) -> None:
    """Kiểm tra giá trị padding của đặc trưng."""

    collator = SignCollator()

    batch = collator(
        [
            pipeline_dataset[0],
            pipeline_dataset[1],
        ]
    )

    mask = batch["src_padding_mask"]

    assert torch.all(batch["src_features"][mask] == 0)


def test_target_padding_values(
    pipeline_dataset,
) -> None:
    """Kiểm tra PAD ID của văn bản."""

    collator = SignCollator(
        pad_id=pipeline_dataset.pad_id,
    )

    batch = collator(
        [
            pipeline_dataset[0],
            pipeline_dataset[1],
        ]
    )

    mask = batch["tgt_padding_mask"]

    assert torch.all(batch["tgt_input_ids"][mask] == pipeline_dataset.pad_id)

    assert torch.all(batch["tgt_labels"][mask] == pipeline_dataset.pad_id)


def test_teacher_forcing(
    pipeline_dataset,
) -> None:
    """Kiểm tra dịch chuỗi mục tiêu một vị trí."""

    collator = SignCollator()

    samples = [
        pipeline_dataset[0],
        pipeline_dataset[1],
        pipeline_dataset[2],
    ]

    batch = collator(samples)

    for index, sample in enumerate(samples):
        length = batch["tgt_lengths"][index].item()

        inputs = batch["tgt_input_ids"][index, :length]

        labels = batch["tgt_labels"][index, :length]

        assert torch.equal(
            inputs,
            sample.token_ids[:-1],
        )

        assert torch.equal(
            labels,
            sample.token_ids[1:],
        )

        assert torch.equal(
            inputs[1:],
            labels[:-1],
        )


def test_mask_dtype(
    pipeline_dataset,
) -> None:
    """Kiểm tra kiểu dữ liệu của mask."""

    collator = SignCollator()

    batch = collator(
        [
            pipeline_dataset[0],
            pipeline_dataset[1],
        ]
    )

    assert batch["src_padding_mask"].dtype == torch.bool

    assert batch["tgt_padding_mask"].dtype == torch.bool


def test_mask_valid_lengths(
    pipeline_dataset,
) -> None:
    """Kiểm tra mask khớp với độ dài thực tế."""

    collator = SignCollator()

    samples = [pipeline_dataset[index] for index in range(len(pipeline_dataset))]

    batch = collator(samples)

    source_lengths = (~batch["src_padding_mask"]).sum(dim=1)

    target_lengths = (~batch["tgt_padding_mask"]).sum(dim=1)

    assert torch.equal(
        source_lengths,
        batch["src_lengths"],
    )

    assert torch.equal(
        target_lengths,
        batch["tgt_lengths"],
    )


def test_zero_features_are_valid(
    pipeline_dataset,
) -> None:
    """Kiểm tra đặc trưng bằng 0 vẫn là dữ liệu hợp lệ."""

    sample = pipeline_dataset[0]

    sample.features.zero_()

    collator = SignCollator()

    batch = collator([sample])

    assert not batch["src_padding_mask"].any()
