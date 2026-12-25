"""Transformer Decoder tự hồi quy cho quá trình sinh văn bản."""

from typing import Any

import torch
from torch import nn

from sign_to_speech.models.layers.attention_masks import (
    create_causal_mask,
)
from sign_to_speech.models.layers.positional_encoding import (
    SinusoidalPositionalEncoding,
)
from sign_to_speech.models.layers.token_embedding import (
    TokenEmbedding,
)


class TextDecoder(nn.Module):
    """Giải mã biểu diễn video thành chuỗi token tiếng Anh.

    Sử dụng Masked Self-Attention để học ngữ cảnh văn bản
    và Cross-Attention để truy xuất biểu diễn từ Sign Encoder.

    Trạng thái ẩn được giữ lại để phục vụ Speech Unit Decoder.
    """

    def __init__(
        self,
        config: dict[str, Any],
    ) -> None:
        super().__init__()

        decoder_config = config["decoder"]

        special_tokens = config["special_tokens"]

        embedding_config = config["embedding"]

        position_config = config["positional_encoding"].copy()

        transformer_config = config["transformer"].copy()

        projection_config = config["output_projection"]

        self.d_model = decoder_config["d_model"]
        self.vocab_size = decoder_config["vocab_size"]

        self.max_target_length = decoder_config["max_target_length"]

        self.pad_id = special_tokens["pad_id"]
        self.unk_id = special_tokens["unk_id"]
        self.bos_id = special_tokens["bos_id"]
        self.eos_id = special_tokens["eos_id"]

        self.tie_weights = embedding_config["tie_weights"]

        self.num_layers = transformer_config.pop("num_layers")
        self.nhead = transformer_config["nhead"]

        # Kiểm tra cấu hình.
        if self.num_layers <= 0:
            raise ValueError("Số lớp Transformer Decoder phải lớn hơn 0.")

        if self.nhead <= 0:
            raise ValueError("Số attention head phải lớn hơn 0.")

        if self.d_model % self.nhead != 0:
            raise ValueError("d_model phải chia hết cho nhead.")

        if transformer_config["dim_feedforward"] <= 0:
            raise ValueError("Kích thước Feed Forward phải lớn hơn 0.")

        if not transformer_config.get("batch_first", False):
            raise ValueError("TextDecoder yêu cầu batch_first=True.")

        if position_config.pop("type") != "sinusoidal":
            raise ValueError("Chưa hỗ trợ phương pháp mã hóa vị trí này.")

        if not 1 <= self.max_target_length <= position_config["max_length"]:
            raise ValueError("Giới hạn độ dài Decoder không hợp lệ.")

        token_ids = [
            self.pad_id,
            self.unk_id,
            self.bos_id,
            self.eos_id,
        ]

        if len(set(token_ids)) != 4:
            raise ValueError("Các special token phải có ID khác nhau.")

        if any(token_id < 0 or token_id >= self.vocab_size for token_id in token_ids):
            raise ValueError("Special token nằm ngoài phạm vi từ vựng.")

        # Bước 1: Token Embedding.
        self.embedding = TokenEmbedding.from_config(config)

        # Bước 2: Mã hóa vị trí.
        self.position = SinusoidalPositionalEncoding(
            d_model=self.d_model,
            **position_config,
        )

        # Bước 3: Xây dựng Transformer Decoder.
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            **transformer_config,
        )

        self.transformer = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=self.num_layers,
            norm=nn.LayerNorm(self.d_model),
        )

        # Khởi tạo độc lập trọng số các lớp Transformer.
        self.reset_parameters()

        # Bước 4: Chiếu biểu diễn về không gian từ vựng.
        self.output_projection = nn.Linear(
            self.d_model,
            self.vocab_size,
            **projection_config,
        )

        # Bước 5: Chia sẻ trọng số với Token Embedding.
        if self.tie_weights:
            self.output_projection.weight = self.embedding.weight

    def reset_parameters(self) -> None:
        """Khởi tạo các ma trận trọng số Transformer."""

        for parameter in self.transformer.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(
        self,
        tgt_input_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Thực hiện giải mã văn bản.

        Args:
            tgt_input_ids:
                Token đầu vào Decoder [B, L].

            memory:
                Biểu diễn đầu ra Encoder [B, S, D].

            memory_padding_mask:
                Padding mask sau Encoder [B, S].

        Returns:
            logits:
                Điểm dự đoán trên từ vựng [B, L, V].

            hidden_states:
                Biểu diễn ngữ cảnh văn bản [B, L, D].
        """

        if tgt_input_ids.ndim != 2:
            raise ValueError("Token đầu vào phải có dạng [B, L].")

        if memory.ndim != 3:
            raise ValueError("Encoder memory phải có dạng [B, S, D].")

        if memory.shape[0] != tgt_input_ids.shape[0]:
            raise ValueError("Batch size giữa Encoder và Decoder không khớp.")

        if memory.shape[-1] != self.d_model:
            raise ValueError("Số chiều Encoder memory không hợp lệ.")

        if memory_padding_mask.shape != memory.shape[:2]:
            raise ValueError("Kích thước memory padding mask không hợp lệ.")

        if memory_padding_mask.dtype != torch.bool:
            raise TypeError("Memory padding mask phải có kiểu torch.bool.")

        # Bước 1: Tạo padding mask cho văn bản.
        tgt_padding_mask = tgt_input_ids.eq(self.pad_id)

        # Bước 2: Tạo causal mask ngăn nhìn trước token.
        causal_mask = create_causal_mask(
            sequence_length=tgt_input_ids.shape[1],
            device=tgt_input_ids.device,
        )

        # Bước 3: Chuyển token ID thành vector embedding.
        features = self.embedding(tgt_input_ids)

        # Bước 4: Bổ sung thông tin vị trí.
        features = self.position(
            features,
            tgt_padding_mask,
        )

        # Bước 5: Giải mã bằng Transformer.
        hidden_states = self.transformer(
            tgt=features,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_padding_mask,
        )

        # Bước 6: Loại bỏ biểu diễn tại vị trí padding.
        hidden_states = hidden_states.masked_fill(
            tgt_padding_mask.unsqueeze(-1),
            0.0,
        )

        # Bước 7: Dự đoán điểm số cho từng token.
        logits = self.output_projection(hidden_states)

        return logits, hidden_states

    def count_parameters(
        self,
        trainable_only: bool = True,
    ) -> int:
        """Đếm số tham số và tránh đếm trùng trọng số dùng chung."""

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )
