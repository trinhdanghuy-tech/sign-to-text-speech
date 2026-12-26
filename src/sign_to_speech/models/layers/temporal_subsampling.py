"""Giảm độ dài chuỗi đặc trưng bằng tích chập một chiều."""

import torch
from torch import nn

from sign_to_speech.data.collate import create_padding_mask


class TemporalSubsampling(nn.Module):
    """Giảm độ dài chuỗi bằng nhiều lớp Conv1D."""

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 2,
        kernel_size: int = 3,
        stride: int | list[int] = 2,
        padding: int = 1,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:

        super().__init__()

        if d_model <= 0:
            raise ValueError("d_model phải lớn hơn 0.")

        if num_layers <= 0:
            raise ValueError("Số lớp phải lớn hơn 0.")

        if kernel_size <= 0:
            raise ValueError("Kernel size phải lớn hơn 0.")

        strides = [stride] * num_layers if type(stride) is int else stride
        if not isinstance(strides, list) or len(strides) != num_layers:
            raise ValueError("Expected one stride per convolution.")
        if any(type(v) is not int or v <= 0 for v in strides):
            raise ValueError("Stride phải lớn hơn 0.")

        if padding < 0:
            raise ValueError("Padding không được âm.")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout phải nằm trong khoảng [0, 1).")

        if activation not in {"gelu", "relu"}:
            raise ValueError(f"Hàm kích hoạt không hợp lệ: {activation}")

        self.d_model = d_model
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        # Các lớp tích chập theo chiều thời gian
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=d_model,
                    out_channels=d_model,
                    kernel_size=kernel_size,
                    stride=layer_stride,
                    padding=padding,
                )
                for layer_stride in strides
            ]
        )

        # Chuẩn hóa riêng sau mỗi lớp Conv1D
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])

        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()

        self.dropout = nn.Dropout(dropout)

    def compute_output_lengths(
        self,
        lengths: torch.Tensor,
        stride: int | None = None,
    ) -> torch.Tensor:
        """Tính độ dài đầu ra sau một lớp Conv1D."""

        return (
            torch.div(
                lengths + 2 * self.padding - self.kernel_size,
                self.convolutions[0].stride[0] if stride is None else stride,
                rounding_mode="floor",
            )
            + 1
        )

    def forward(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Giảm độ dài chuỗi và cập nhật padding mask.

        Args:
            features: Tensor đặc trưng [B, T, D].
            lengths: Độ dài thực tế của từng mẫu [B].

        Returns:
            Đặc trưng, độ dài và padding mask sau tích chập.
        """

        if features.ndim != 3:
            raise ValueError("Tensor đầu vào phải có dạng [B, T, D].")

        if features.shape[-1] != self.d_model:
            raise ValueError("Số chiều đặc trưng không hợp lệ.")

        if lengths.ndim != 1:
            raise ValueError("Tensor độ dài phải có một chiều.")

        if lengths.shape[0] != features.shape[0]:
            raise ValueError("Số lượng độ dài không khớp batch size.")

        if lengths.dtype != torch.long:
            raise TypeError("Độ dài chuỗi phải có kiểu torch.long.")

        lengths = lengths.to(features.device)

        mask = create_padding_mask(
            lengths,
            features.shape[1],
        )

        # Loại bỏ ảnh hưởng của vùng padding
        output = features.masked_fill(
            mask.unsqueeze(-1),
            0.0,
        )

        for convolution, norm in zip(
            self.convolutions,
            self.norms,
            strict=True,
        ):
            new_lengths = self.compute_output_lengths(lengths, convolution.stride[0])

            if torch.any(new_lengths <= 0):
                raise ValueError("Chuỗi quá ngắn với cấu hình Conv1D hiện tại.")

            # Conv1D yêu cầu định dạng [B, D, T]
            output = output.transpose(1, 2)

            output = convolution(output)

            # Chuyển về định dạng [B, T, D]
            output = output.transpose(1, 2)

            output = norm(output)

            output = self.activation(output)

            output = self.dropout(output)

            lengths = new_lengths

            # Tạo lại mask sau mỗi lớp tích chập
            mask = create_padding_mask(
                lengths,
                output.shape[1],
            )

            # Đảm bảo padding không lan sang lớp tiếp theo
            output = output.masked_fill(
                mask.unsqueeze(-1),
                0.0,
            )

        return output, lengths, mask
