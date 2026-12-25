"""Mô hình dịch ngôn ngữ ký hiệu sang văn bản tiếng Anh."""

from typing import Any, NamedTuple

import torch
from torch import nn

from sign_to_speech.models.decoders.text_decoder import TextDecoder
from sign_to_speech.models.encoders.sign_encoder import SignEncoder


class SignToTextOutput(NamedTuple):
    """Kết quả đầu ra của mô hình Sign-to-Text.

    Attributes:
        logits:
            Điểm dự đoán trên toàn bộ từ vựng [B, L, V].

        hidden_states:
            Trạng thái ẩn của Text Decoder [B, L, D].

        memory:
            Biểu diễn ngữ cảnh của Sign Encoder [B, S, D].

        memory_lengths:
            Độ dài chuỗi sau Temporal Subsampling [B].

        memory_padding_mask:
            Padding mask của Encoder [B, S].
    """

    logits: torch.Tensor
    hidden_states: torch.Tensor
    memory: torch.Tensor
    memory_lengths: torch.Tensor
    memory_padding_mask: torch.Tensor


class SignToTextModel(nn.Module):
    """Mô hình Transformer dịch ngôn ngữ ký hiệu sang văn bản.

    Tích hợp Sign Encoder và Text Decoder thành một mô hình
    thống nhất phục vụ huấn luyện và suy luận.

    Các biểu diễn trung gian được giữ lại để hỗ trợ
    kiến trúc Two-Pass Multi-Task Transformer.
    """

    def __init__(
        self,
        encoder_config: dict[str, Any],
        decoder_config: dict[str, Any],
    ) -> None:
        super().__init__()

        encoder_dim = encoder_config["encoder"]["d_model"]

        decoder_dim = decoder_config["decoder"]["d_model"]

        if encoder_dim != decoder_dim:
            raise ValueError("Encoder và Decoder phải có cùng d_model.")

        self.d_model = encoder_dim

        # Khởi tạo bộ mã hóa đặc trưng thị giác.
        self.encoder = SignEncoder(encoder_config)

        # Khởi tạo bộ giải mã văn bản.
        self.decoder = TextDecoder(decoder_config)

        # Thông tin từ vựng và token đặc biệt.
        self.vocab_size = self.decoder.vocab_size

        self.pad_id = self.decoder.pad_id
        self.unk_id = self.decoder.unk_id
        self.bos_id = self.decoder.bos_id
        self.eos_id = self.decoder.eos_id

        self.max_target_length = self.decoder.max_target_length

    def encode(
        self,
        src_features: torch.Tensor,
        src_lengths: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Mã hóa chuỗi đặc trưng ngôn ngữ ký hiệu.

        Args:
            src_features: Đặc trưng I3D [B, T, 1024].
            src_lengths: Độ dài hợp lệ của từng video [B].

        Returns:
            Encoder memory, độ dài và padding mask.
        """

        return self.encoder(
            src_features,
            src_lengths,
        )

    def decode(
        self,
        tgt_input_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
    ]:
        """Giải mã biểu diễn video thành token văn bản.

        Args:
            tgt_input_ids: Token đầu vào Decoder [B, L].
            memory: Biểu diễn Encoder [B, S, D].
            memory_padding_mask: Padding mask [B, S].

        Returns:
            Logits và trạng thái ẩn của Text Decoder.
        """

        return self.decoder(
            tgt_input_ids,
            memory,
            memory_padding_mask,
        )

    def forward(
        self,
        src_features: torch.Tensor,
        src_lengths: torch.Tensor,
        tgt_input_ids: torch.Tensor,
    ) -> SignToTextOutput:
        """Thực hiện lan truyền thuận toàn bộ mô hình.

        Args:
            src_features: Đặc trưng I3D [B, T, 1024].
            src_lengths: Độ dài chuỗi nguồn [B].
            tgt_input_ids: Token đầu vào Decoder [B, L].

        Returns:
            Kết quả của mô hình Sign-to-Text.
        """

        # Bước 1: Mã hóa đặc trưng thị giác.
        memory, memory_lengths, memory_padding_mask = self.encode(
            src_features,
            src_lengths,
        )

        # Bước 2: Giải mã văn bản.
        logits, hidden_states = self.decode(
            tgt_input_ids,
            memory,
            memory_padding_mask,
        )

        # Bước 3: Trả về kết quả và biểu diễn trung gian.
        return SignToTextOutput(
            logits=logits,
            hidden_states=hidden_states,
            memory=memory,
            memory_lengths=memory_lengths,
            memory_padding_mask=memory_padding_mask,
        )

    def count_parameters(
        self,
        trainable_only: bool = True,
    ) -> int:
        """Đếm số tham số của toàn bộ mô hình."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )

    def parameter_summary(self) -> dict[str, int]:
        """Thống kê số tham số theo từng thành phần."""

        total = self.count_parameters(trainable_only=False)

        trainable = self.count_parameters(trainable_only=True)

        return {
            "encoder": self.encoder.count_parameters(trainable_only=False),
            "decoder": self.decoder.count_parameters(trainable_only=False),
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }
