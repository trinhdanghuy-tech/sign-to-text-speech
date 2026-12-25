"""Ghép các mẫu How2Sign thành batch với Dynamic Padding."""

from typing import TypedDict

import torch
from torch.nn.utils.rnn import pad_sequence

from sign_to_speech.data.dataset import SignSample


class SignBatch(TypedDict):
    """Cấu trúc batch đầu vào của Transformer."""

    sample_ids: list[str]

    src_features: torch.Tensor
    src_lengths: torch.Tensor
    src_padding_mask: torch.Tensor

    tgt_input_ids: torch.Tensor
    tgt_labels: torch.Tensor
    tgt_lengths: torch.Tensor
    tgt_padding_mask: torch.Tensor

    translations: list[str]


def create_padding_mask(
    lengths: torch.Tensor,
    max_length: int,
) -> torch.Tensor:
    """Tạo mask với True tại các vị trí padding."""

    if lengths.ndim != 1:
        raise ValueError("Tensor độ dài phải có một chiều.")

    if lengths.numel() == 0:
        raise ValueError("Danh sách độ dài không được rỗng.")

    if torch.any(lengths <= 0):
        raise ValueError("Độ dài chuỗi phải lớn hơn 0.")

    if torch.any(lengths > max_length):
        raise ValueError("Có chuỗi vượt giới hạn tạo mask.")

    positions = torch.arange(
        max_length,
        device=lengths.device,
    )

    return positions.unsqueeze(0) >= lengths.unsqueeze(1)


class SignCollator:
    """Ghép dữ liệu thị giác và văn bản thành một batch."""

    def __init__(
        self,
        pad_id: int = 0,
        feature_padding_value: float = 0.0,
    ) -> None:

        self.pad_id = pad_id

        self.feature_padding_value = feature_padding_value

    def __call__(
        self,
        samples: list[SignSample],
    ) -> SignBatch:
        """Tạo batch và các padding mask tương ứng."""

        if not samples:
            raise ValueError("Không thể tạo batch từ danh sách rỗng.")

        sample_ids = [sample.sample_id for sample in samples]

        translations = [sample.translation for sample in samples]

        # ==============================================
        # Xử lý đặc trưng đầu vào
        # ==============================================

        features = [sample.features for sample in samples]

        if any(feature.ndim != 2 for feature in features):
            raise ValueError("Mỗi tensor đặc trưng phải có hai chiều.")

        feature_dims = {feature.shape[1] for feature in features}

        if len(feature_dims) != 1:
            raise ValueError("Các mẫu không cùng số chiều đặc trưng.")

        # Độ dài thực tế sau Feature Processor
        src_lengths = torch.tensor(
            [feature.shape[0] for feature in features],
            dtype=torch.long,
        )

        src_features = pad_sequence(
            features,
            batch_first=True,
            padding_value=self.feature_padding_value,
        )

        src_padding_mask = create_padding_mask(
            src_lengths,
            src_features.shape[1],
        )

        # ==============================================
        # Xử lý văn bản mục tiêu
        # ==============================================

        token_sequences = [sample.token_ids for sample in samples]

        if any(tokens.ndim != 1 or tokens.numel() < 2 for tokens in token_sequences):
            raise ValueError("Chuỗi token mục tiêu không hợp lệ.")

        # Decoder nhận BOS và các token nội dung
        decoder_inputs = [tokens[:-1] for tokens in token_sequences]

        # Nhãn gồm các token nội dung và EOS
        decoder_labels = [tokens[1:] for tokens in token_sequences]

        tgt_lengths = torch.tensor(
            [tokens.numel() for tokens in decoder_inputs],
            dtype=torch.long,
        )

        tgt_input_ids = pad_sequence(
            decoder_inputs,
            batch_first=True,
            padding_value=self.pad_id,
        )

        tgt_labels = pad_sequence(
            decoder_labels,
            batch_first=True,
            padding_value=self.pad_id,
        )

        tgt_padding_mask = create_padding_mask(
            tgt_lengths,
            tgt_input_ids.shape[1],
        )

        return {
            "sample_ids": sample_ids,
            "src_features": src_features,
            "src_lengths": src_lengths,
            "src_padding_mask": src_padding_mask,
            "tgt_input_ids": tgt_input_ids,
            "tgt_labels": tgt_labels,
            "tgt_lengths": tgt_lengths,
            "tgt_padding_mask": tgt_padding_mask,
            "translations": translations,
        }
