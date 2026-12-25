"""Kiểm thử khả năng tái lập thực nghiệm."""

import random

import numpy as np
import pytest
import torch

from sign_to_speech.utils.seed import (
    create_generator,
    seed_worker,
    set_seed,
    validate_seed,
)


@pytest.fixture(autouse=True)
def restore_random_state():
    """Khôi phục trạng thái ngẫu nhiên sau mỗi bài kiểm thử."""

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()

    deterministic = torch.are_deterministic_algorithms_enabled()

    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark

    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    yield

    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)

    torch.use_deterministic_algorithms(deterministic)

    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark

    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


@pytest.mark.parametrize("seed", [0, 1, 42, 2026, 2**32 - 1])
def test_valid_seed(seed: int) -> None:
    """Kiểm tra các giá trị seed hợp lệ."""

    validate_seed(seed)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_invalid_seed_range(seed: int) -> None:
    """Kiểm tra seed nằm ngoài phạm vi cho phép."""

    with pytest.raises(ValueError):
        validate_seed(seed)


@pytest.mark.parametrize("seed", [True, False, 1.5, "42", None])
def test_invalid_seed_type(seed) -> None:
    """Kiểm tra seed không đúng kiểu dữ liệu."""

    with pytest.raises(TypeError):
        validate_seed(seed)


def test_python_random_reproducibility() -> None:
    """Kiểm tra khả năng tái lập của Python random."""

    set_seed(42)

    first = [random.random() for _ in range(10)]

    set_seed(42)

    second = [random.random() for _ in range(10)]

    assert first == second


def test_numpy_reproducibility() -> None:
    """Kiểm tra khả năng tái lập của NumPy."""

    set_seed(42)

    first = np.random.rand(10)

    set_seed(42)

    second = np.random.rand(10)

    np.testing.assert_array_equal(first, second)


def test_torch_reproducibility() -> None:
    """Kiểm tra khả năng tái lập của PyTorch CPU."""

    set_seed(42)

    first = torch.randn(8, 128)

    set_seed(42)

    second = torch.randn(8, 128)

    assert torch.equal(first, second)


def test_different_seeds() -> None:
    """Kiểm tra hai seed khác nhau tạo kết quả khác nhau."""

    set_seed(42)

    first = torch.randn(32)

    set_seed(123)

    second = torch.randn(32)

    assert not torch.equal(first, second)


def test_generator_reproducibility() -> None:
    """Kiểm tra bộ sinh số ngẫu nhiên của DataLoader."""

    generator_a = create_generator(42)
    generator_b = create_generator(42)

    first = torch.randperm(100, generator=generator_a)

    second = torch.randperm(100, generator=generator_b)

    assert torch.equal(first, second)


def test_seed_worker() -> None:
    """Kiểm tra khả năng đồng bộ seed cho worker."""

    torch.manual_seed(42)

    seed_worker(0)

    first_python = random.random()
    first_numpy = np.random.rand()

    torch.manual_seed(42)

    seed_worker(0)

    second_python = random.random()
    second_numpy = np.random.rand()

    assert first_python == second_python
    assert first_numpy == second_numpy


def test_deterministic_mode() -> None:
    """Kiểm tra chế độ tính toán xác định."""

    set_seed(42, deterministic=True)

    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark


def test_non_deterministic_mode() -> None:
    """Kiểm tra chế độ huấn luyện thông thường."""

    set_seed(42, deterministic=False)

    assert not torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.deterministic
    assert torch.backends.cudnn.benchmark


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Máy không hỗ trợ CUDA.",
)
def test_cuda_reproducibility() -> None:
    """Kiểm tra khả năng tái lập số ngẫu nhiên trên GPU."""

    set_seed(42)

    first = torch.randn(16, 256, device="cuda")

    set_seed(42)

    second = torch.randn(16, 256, device="cuda")

    assert torch.equal(first, second)
