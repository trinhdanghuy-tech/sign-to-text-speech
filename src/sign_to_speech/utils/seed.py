"""Quản lý seed và khả năng tái lập thực nghiệm."""

import random

import numpy as np
import torch


def validate_seed(seed: int) -> None:
    """Kiểm tra tính hợp lệ của seed."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("Seed phải là số nguyên.")

    if not 0 <= seed < 2**32:
        raise ValueError("Seed phải nằm trong khoảng từ 0 đến 2^32 - 1.")


def set_seed(
    seed: int = 42,
    deterministic: bool = False,
) -> None:
    """Thiết lập seed cho Python, NumPy và PyTorch.

    Args:
        seed: Giá trị seed dùng cho thực nghiệm.
        deterministic: Bật chế độ tính toán xác định của PyTorch.
    """

    validate_seed(seed)

    # Thiết lập seed cho Python
    random.seed(seed)

    # Thiết lập seed cho NumPy
    np.random.seed(seed)

    # Thiết lập seed cho PyTorch
    torch.manual_seed(seed)

    # Thiết lập seed cho toàn bộ GPU CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Quản lý thuật toán cuDNN
    torch.backends.cudnn.deterministic = deterministic

    torch.backends.cudnn.benchmark = not deterministic

    # Yêu cầu PyTorch sử dụng thuật toán xác định khi được bật
    torch.use_deterministic_algorithms(deterministic)


def create_generator(seed: int = 42) -> torch.Generator:
    """Tạo bộ sinh số ngẫu nhiên cho PyTorch DataLoader."""

    validate_seed(seed)

    generator = torch.Generator()

    generator.manual_seed(seed)

    return generator


def seed_worker(worker_id: int) -> None:
    """Thiết lập seed cho từng worker của DataLoader.

    PyTorch đã gán seed riêng cho mỗi worker.
    Hàm này đồng bộ seed đó với NumPy và Python.
    """

    worker_seed = torch.initial_seed() % (2**32)

    np.random.seed(worker_seed)

    random.seed(worker_seed)
