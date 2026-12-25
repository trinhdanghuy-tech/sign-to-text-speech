"""Kiểm thử bộ xử lý đặc trưng I3D."""

from pathlib import Path

import numpy as np
import pytest
import torch

from sign_to_speech.preprocessing.feature_processor import (
    I3DFeatureProcessor,
)


@pytest.fixture
def processor() -> I3DFeatureProcessor:
    """Tạo bộ xử lý I3D mặc định."""

    return I3DFeatureProcessor()


def test_default_configuration(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra cấu hình mặc định."""

    assert processor.input_dim == 1024
    assert processor.max_source_length == 512
    assert processor.min_source_length == 1
    assert processor.temporal_sampling == "uniform"


def test_from_config() -> None:
    """Kiểm tra khởi tạo từ dictionary cấu hình."""

    config = {
        "features": {
            "i3d": {
                "input_dim": 1024,
            }
        },
        "preprocessing": {
            "max_source_length": 256,
            "min_source_length": 1,
            "temporal_sampling": "uniform",
            "check_finite": True,
        },
    }

    processor = I3DFeatureProcessor.from_config(config)

    assert processor.input_dim == 1024
    assert processor.max_source_length == 256


@pytest.mark.parametrize(
    ("input_length", "expected_length"),
    [
        (1, 1),
        (10, 10),
        (90, 90),
        (337, 337),
        (512, 512),
        (513, 512),
        (638, 512),
        (1024, 512),
        (3577, 512),
    ],
)
def test_feature_shape(
    processor: I3DFeatureProcessor,
    input_length: int,
    expected_length: int,
) -> None:
    """Kiểm tra kích thước tensor sau khi xử lý."""

    features = np.zeros(
        (input_length, 1024),
        dtype=np.float32,
    )

    output = processor(features)

    assert output.shape == (expected_length, 1024)


def test_float64_conversion(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra chuyển đổi float64 sang float32."""

    features = np.ones(
        (120, 1024),
        dtype=np.float64,
    )

    output = processor(features)

    assert output.dtype == torch.float32


def test_cpu_tensor(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra tensor đầu ra nằm trên CPU."""

    features = np.ones(
        (100, 1024),
        dtype=np.float32,
    )

    output = processor(features)

    assert output.device.type == "cpu"


def test_contiguous_tensor(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra tensor có bộ nhớ liên tục."""

    features = np.ones(
        (1024, 100),
        dtype=np.float32,
    ).T

    output = processor(features)

    assert output.is_contiguous()


def test_preserve_short_sequence(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra bảo toàn chuỗi ngắn."""

    rng = np.random.default_rng(42)

    features = rng.random(
        (100, 1024),
        dtype=np.float32,
    )

    output = processor(features)

    np.testing.assert_array_equal(
        output.numpy(),
        features,
    )


def test_uniform_sampling() -> None:
    """Kiểm tra các vị trí lấy mẫu đều."""

    processor = I3DFeatureProcessor(
        input_dim=1,
        max_source_length=5,
    )

    features = np.arange(
        10,
        dtype=np.float32,
    ).reshape(10, 1)

    output = processor(features)

    expected = torch.tensor(
        [[0], [2], [4], [7], [9]],
        dtype=torch.float32,
    )

    assert torch.equal(output, expected)


def test_sampling_preserves_endpoints(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra giữ bước thời gian đầu và cuối."""

    features = np.arange(
        1000 * 1024,
        dtype=np.float32,
    ).reshape(1000, 1024)

    output = processor(features)

    np.testing.assert_array_equal(
        output[0].numpy(),
        features[0],
    )

    np.testing.assert_array_equal(
        output[-1].numpy(),
        features[-1],
    )


def test_single_step_sampling() -> None:
    """Kiểm tra lấy một bước thời gian ở giữa chuỗi."""

    processor = I3DFeatureProcessor(
        input_dim=1,
        max_source_length=1,
    )

    features = np.arange(
        10,
        dtype=np.float32,
    ).reshape(10, 1)

    output = processor(features)

    assert output.item() == 5.0


def test_empty_features(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra chuỗi đặc trưng rỗng."""

    features = np.empty(
        (0, 1024),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        processor(features)


def test_invalid_input_type(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra đầu vào không phải NumPy ndarray."""

    with pytest.raises(TypeError):
        processor([1, 2, 3])


def test_invalid_dimensions(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra tensor sai số chiều."""

    features = np.zeros(
        (10, 33, 3),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        processor(features)


def test_invalid_feature_dimension(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra số chiều đặc trưng không đúng."""

    features = np.zeros(
        (120, 512),
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        processor(features)


def test_invalid_dtype(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra kiểu dữ liệu không hợp lệ."""

    features = np.zeros(
        (120, 1024),
        dtype=np.int32,
    )

    with pytest.raises(TypeError):
        processor(features)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_values(
    processor: I3DFeatureProcessor,
    invalid_value: float,
) -> None:
    """Kiểm tra phát hiện NaN và Inf."""

    features = np.zeros(
        (120, 1024),
        dtype=np.float32,
    )

    features[0, 0] = invalid_value

    with pytest.raises(ValueError):
        processor(features)


def test_float32_overflow(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra tràn số khi chuyển kiểu dữ liệu."""

    features = np.full(
        (10, 1024),
        1e100,
        dtype=np.float64,
    )

    with pytest.raises(ValueError):
        processor(features)


def test_read_only_array(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra xử lý mảng chỉ đọc."""

    features = np.ones(
        (10, 1024),
        dtype=np.float32,
    )

    features.setflags(write=False)

    output = processor(features)

    assert output.shape == (10, 1024)

    output[0, 0] = 10.0

    assert features[0, 0] == 1.0


def test_load_npy(
    processor: I3DFeatureProcessor,
    tmp_path: Path,
) -> None:
    """Kiểm tra đọc dữ liệu từ file NPY."""

    file_path = tmp_path / "sample.npy"

    features = np.ones(
        (100, 1024),
        dtype=np.float32,
    )

    np.save(file_path, features)

    output = processor.load(file_path)

    assert output.shape == (100, 1024)

    assert output.dtype == torch.float32


def test_missing_file(
    processor: I3DFeatureProcessor,
    tmp_path: Path,
) -> None:
    """Kiểm tra file không tồn tại."""

    with pytest.raises(FileNotFoundError):
        processor.load(tmp_path / "missing.npy")


def test_invalid_file_extension(
    processor: I3DFeatureProcessor,
    tmp_path: Path,
) -> None:
    """Kiểm tra file sai định dạng."""

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "invalid",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        processor.load(file_path)


def test_corrupted_npy(
    processor: I3DFeatureProcessor,
    tmp_path: Path,
) -> None:
    """Kiểm tra file NPY bị hỏng."""

    file_path = tmp_path / "corrupted.npy"

    file_path.write_bytes(b"invalid numpy data")

    with pytest.raises(ValueError):
        processor.load(file_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": 0},
        {"input_dim": -1},
        {"max_source_length": 0},
        {"min_source_length": 0},
        {"min_source_length": 513},
        {"temporal_sampling": "unsupported"},
    ],
)
def test_invalid_configuration(kwargs: dict) -> None:
    """Kiểm tra các cấu hình không hợp lệ."""

    with pytest.raises(ValueError):
        I3DFeatureProcessor(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_dim": True},
        {"max_source_length": 1.5},
        {"check_finite": "yes"},
    ],
)
def test_invalid_configuration_type(kwargs: dict) -> None:
    """Kiểm tra cấu hình sai kiểu dữ liệu."""

    with pytest.raises(TypeError):
        I3DFeatureProcessor(**kwargs)


def test_repr(
    processor: I3DFeatureProcessor,
) -> None:
    """Kiểm tra biểu diễn thông tin bộ xử lý."""

    result = repr(processor)

    assert "I3DFeatureProcessor" in result
    assert "1024" in result
    assert "512" in result
    assert "uniform" in result
