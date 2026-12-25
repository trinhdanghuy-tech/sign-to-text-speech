"""Quản lý thiết bị và độ chính xác huấn luyện."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class TrainingRuntime:
    """Thông tin môi trường thực thi huấn luyện."""

    device: torch.device
    precision: str

    @property
    def mixed_precision(self) -> bool:
        return self.precision in {"fp16", "bf16"}

    @property
    def amp_dtype(self) -> torch.dtype | None:
        if self.precision == "fp16":
            return torch.float16

        if self.precision == "bf16":
            return torch.bfloat16

        return None

    @property
    def scaler_enabled(self) -> bool:
        return self.device.type == "cuda" and self.precision == "fp16"

    def autocast(self):
        """Tạo context cho Automatic Mixed Precision."""

        if not self.mixed_precision:
            return nullcontext()

        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
        )

    def create_grad_scaler(self) -> torch.amp.GradScaler:
        """Khởi tạo Gradient Scaler."""

        return torch.amp.GradScaler(
            "cuda",
            enabled=self.scaler_enabled,
        )


def resolve_device(device_name: str = "auto") -> torch.device:
    """Xác định thiết bị thực thi."""

    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device_name == "cpu":
        return torch.device("cpu")

    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but CUDA is unavailable.")

        return torch.device("cuda")

    raise ValueError(f"Unsupported device: {device_name}")


def resolve_runtime(
    config: dict[str, Any],
) -> TrainingRuntime:
    """Xác định thiết bị và precision từ cấu hình."""

    device = resolve_device(config["experiment"]["device"])

    training = config["training"]

    precision = training["precision"]
    mixed_precision = training["mixed_precision"]

    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported precision: {precision}")

    if not mixed_precision or precision == "fp32":
        return TrainingRuntime(
            device=device,
            precision="fp32",
        )

    if device.type == "cpu":
        if precision == "auto":
            return TrainingRuntime(
                device=device,
                precision="fp32",
            )

        raise ValueError("This project only enables AMP on CUDA.")

    if precision == "auto":
        precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp16"

    if precision == "bf16":
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Native BF16 is not supported by this GPU.")

    return TrainingRuntime(
        device=device,
        precision=precision,
    )
