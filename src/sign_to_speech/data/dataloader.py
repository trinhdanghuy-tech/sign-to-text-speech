"""Khởi tạo PyTorch DataLoader cho bộ dữ liệu How2Sign."""

from typing import Any

import torch
from torch.utils.data import DataLoader

from sign_to_speech.data.collate import SignCollator
from sign_to_speech.data.dataset import How2SignDataset
from sign_to_speech.utils.seed import (
    create_generator,
    seed_worker,
)


def create_dataloader(
    dataset: How2SignDataset,
    config: dict[str, Any],
) -> DataLoader:
    """Khởi tạo DataLoader từ Dataset và cấu hình YAML."""

    loader_config = config["dataloader"]

    preprocessing_config = config["preprocessing"]

    batch_size = loader_config["batch_size"]

    num_workers = loader_config["num_workers"]

    if batch_size <= 0:
        raise ValueError("Batch size phải lớn hơn 0.")

    if num_workers < 0:
        raise ValueError("Số worker không được âm.")

    is_training = dataset.split == "train"

    collator = SignCollator(
        pad_id=dataset.pad_id,
        feature_padding_value=preprocessing_config["padding_value"],
    )

    generator = create_generator(config["seed"])

    # Chỉ bật pin_memory khi CUDA được hỗ trợ
    pin_memory = loader_config["pin_memory"] and torch.cuda.is_available()

    loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": (loader_config["shuffle_train"] if is_training else False),
        "num_workers": num_workers,
        "collate_fn": collator,
        "pin_memory": pin_memory,
        "drop_last": (loader_config["drop_last_train"] if is_training else False),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }

    # Các tham số này chỉ áp dụng khi sử dụng worker
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = loader_config["persistent_workers"]

        loader_kwargs["prefetch_factor"] = loader_config["prefetch_factor"]

    return DataLoader(**loader_kwargs)
