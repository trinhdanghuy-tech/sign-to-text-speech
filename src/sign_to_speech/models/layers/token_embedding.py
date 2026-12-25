"""Lớp embedding cho chuỗi token văn bản."""

import math
from typing import Any

import torch
from torch import nn


class TokenEmbedding(nn.Module):
    """Ánh xạ token ID thành vector đặc trưng có thể học được.

    Hỗ trợ nhân hệ số căn bậc hai của d_model theo kiến trúc
    Transformer và loại bỏ ảnh hưởng của padding token.
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 256,
        padding_idx: int = 0,
        scale_embedding: bool = True,
    ) -> None:
        super().__init__()

        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int):
            raise TypeError("vocab_size phải là số nguyên.")

        if isinstance(d_model, bool) or not isinstance(d_model, int):
            raise TypeError("d_model phải là số nguyên.")

        if isinstance(padding_idx, bool) or not isinstance(padding_idx, int):
            raise TypeError("padding_idx phải là số nguyên.")

        if not isinstance(scale_embedding, bool):
            raise TypeError("scale_embedding phải là boolean.")

        if vocab_size <= 0:
            raise ValueError("Kích thước từ vựng phải lớn hơn 0.")

        if d_model <= 0:
            raise ValueError("d_model phải lớn hơn 0.")

        if not 0 <= padding_idx < vocab_size:
            raise ValueError("padding_idx phải nằm trong phạm vi từ vựng.")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.padding_idx = padding_idx
        self.scale_embedding = scale_embedding

        self.scale = math.sqrt(d_model) if scale_embedding else 1.0

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

        self.reset_parameters()

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
    ) -> "TokenEmbedding":
        """Khởi tạo TokenEmbedding từ cấu hình Text Decoder."""

        decoder_config = config["decoder"]

        embedding_config = config["embedding"]

        special_tokens = config["special_tokens"]

        return cls(
            vocab_size=decoder_config["vocab_size"],
            d_model=decoder_config["d_model"],
            padding_idx=special_tokens["pad_id"],
            scale_embedding=embedding_config["scale_embedding"],
        )

    def reset_parameters(self) -> None:
        """Khởi tạo trọng số và đưa vector padding về 0."""

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=self.d_model**-0.5,
        )

        with torch.no_grad():
            self.embedding.weight[self.padding_idx].zero_()

    @property
    def weight(self) -> nn.Parameter:
        """Truy cập trọng số để hỗ trợ weight tying."""

        return self.embedding.weight

    def forward(
        self,
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Chuyển token ID thành vector embedding.

        Args:
            token_ids: Tensor token ID có dạng [B, T].

        Returns:
            Tensor đặc trưng có dạng [B, T, D].
        """

        if token_ids.ndim != 2:
            raise ValueError("Token ID phải có kích thước [B, T].")

        if token_ids.dtype != torch.long:
            raise TypeError("Token ID phải có kiểu torch.long.")

        if token_ids.numel() == 0:
            raise ValueError("Chuỗi token không được rỗng.")

        output = self.embedding(token_ids)

        output = output * self.scale

        # Bảo đảm đầu ra padding luôn bằng 0 khi chia sẻ trọng số.
        padding_mask = token_ids.eq(self.padding_idx)

        output = output.masked_fill(
            padding_mask.unsqueeze(-1),
            0.0,
        )

        return output

    def extra_repr(self) -> str:
        """Hiển thị thông tin cấu hình embedding."""

        return (
            f"vocab_size={self.vocab_size}, "
            f"d_model={self.d_model}, "
            f"padding_idx={self.padding_idx}, "
            f"scale={self.scale}"
        )
