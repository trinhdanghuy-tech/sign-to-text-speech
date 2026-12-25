"""Tiền xử lý đặc trưng I3D cho bài toán dịch ngôn ngữ ký hiệu."""

from pathlib import Path
from typing import Any

import numpy as np
import torch


class I3DFeatureProcessor:
    """Đọc, kiểm tra và tiền xử lý chuỗi đặc trưng I3D."""

    def __init__(
        self,
        input_dim: int = 1024,
        max_source_length: int = 512,
        min_source_length: int = 1,
        temporal_sampling: str = "uniform",
        check_finite: bool = True,
    ) -> None:
        """Khởi tạo bộ xử lý đặc trưng I3D."""

        for name, value in (
            ("input_dim", input_dim),
            ("max_source_length", max_source_length),
            ("min_source_length", min_source_length),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} phải là số nguyên.")

            if value <= 0:
                raise ValueError(f"{name} phải lớn hơn 0.")

        if min_source_length > max_source_length:
            raise ValueError("Độ dài tối thiểu không được lớn hơn độ dài tối đa.")

        if temporal_sampling != "uniform":
            raise ValueError(f"Phương pháp lấy mẫu chưa được hỗ trợ: {temporal_sampling}")

        if not isinstance(check_finite, bool):
            raise TypeError("check_finite phải là giá trị boolean.")

        self.input_dim = input_dim
        self.max_source_length = max_source_length
        self.min_source_length = min_source_length
        self.temporal_sampling = temporal_sampling
        self.check_finite = check_finite

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
    ) -> "I3DFeatureProcessor":
        """Khởi tạo bộ xử lý từ cấu hình How2Sign."""

        feature_config = config["features"]["i3d"]

        preprocessing_config = config["preprocessing"]

        return cls(
            input_dim=feature_config["input_dim"],
            max_source_length=preprocessing_config["max_source_length"],
            min_source_length=preprocessing_config["min_source_length"],
            temporal_sampling=preprocessing_config["temporal_sampling"],
            check_finite=preprocessing_config["check_finite"],
        )

    def validate(self, features: np.ndarray) -> None:
        """Kiểm tra tính hợp lệ của đặc trưng I3D."""

        if not isinstance(features, np.ndarray):
            raise TypeError("Đặc trưng đầu vào phải là NumPy ndarray.")

        if features.ndim != 2:
            raise ValueError(f"I3D phải có 2 chiều, nhận được {features.ndim} chiều.")

        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"Số chiều đặc trưng không hợp lệ. "
                f"Mong đợi {self.input_dim}, "
                f"nhận được {features.shape[1]}."
            )

        if features.shape[0] < self.min_source_length:
            raise ValueError(f"Chuỗi đặc trưng quá ngắn: {features.shape[0]}.")

        if not np.issubdtype(features.dtype, np.floating):
            raise TypeError(f"Kiểu dữ liệu đặc trưng không hợp lệ: {features.dtype}")

        if self.check_finite and not np.isfinite(features).all():
            raise ValueError("Đặc trưng chứa NaN hoặc Inf.")

    def uniform_temporal_sampling(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        """Lấy mẫu đều trên toàn bộ chiều thời gian."""

        sequence_length = features.shape[0]

        if sequence_length <= self.max_source_length:
            return features

        if self.max_source_length == 1:
            middle_index = sequence_length // 2

            return features[middle_index : middle_index + 1]

        indices = np.linspace(
            start=0,
            stop=sequence_length - 1,
            num=self.max_source_length,
        )

        indices = np.rint(indices).astype(np.int64)

        return features[indices]

    def process(
        self,
        features: np.ndarray,
    ) -> torch.Tensor:
        """Chuyển đặc trưng NumPy thành tensor PyTorch float32."""

        # Kiểm tra dữ liệu trước khi lấy mẫu
        self.validate(features)

        # Giảm độ dài nếu vượt giới hạn
        features = self.uniform_temporal_sampling(features)

        # Đảm bảo dữ liệu liên tục trong bộ nhớ
        with np.errstate(over="ignore", invalid="ignore"):
            features = np.ascontiguousarray(
                features,
                dtype=np.float32,
            )

        # Phát hiện giá trị tràn sau khi chuyển kiểu
        if self.check_finite and not np.isfinite(features).all():
            raise ValueError("Đặc trưng không hợp lệ sau khi chuyển sang float32.")

        # Tránh tạo tensor từ vùng nhớ chỉ đọc
        if not features.flags.writeable:
            features = features.copy()

        return torch.from_numpy(features)

    def load(
        self,
        file_path: str | Path,
    ) -> torch.Tensor:
        """Đọc và tiền xử lý đặc trưng từ tệp NPY."""

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp đặc trưng: {path}")

        if path.suffix.lower() != ".npy":
            raise ValueError(f"Định dạng tệp không hợp lệ: {path.suffix}")

        try:
            features = np.load(
                path,
                allow_pickle=False,
            )

            return self.process(features)

        except (ValueError, TypeError, OSError, EOFError) as error:
            raise ValueError(f"Không thể xử lý đặc trưng {path}: {error}") from error

    def __call__(
        self,
        features: np.ndarray,
    ) -> torch.Tensor:
        """Cho phép sử dụng bộ xử lý như một hàm."""

        return self.process(features)

    def __repr__(self) -> str:
        """Hiển thị cấu hình của bộ xử lý."""

        return (
            f"I3DFeatureProcessor("
            f"input_dim={self.input_dim}, "
            f"max_source_length={self.max_source_length}, "
            f"min_source_length={self.min_source_length}, "
            f"temporal_sampling='{self.temporal_sampling}', "
            f"check_finite={self.check_finite})"
        )
