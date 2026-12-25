"""PyTorch Dataset cho bài toán dịch ngôn ngữ ký hiệu How2Sign."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from sign_to_speech.data.manifest import ManifestRecord
from sign_to_speech.preprocessing.feature_processor import (
    I3DFeatureProcessor,
)
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)


@dataclass(slots=True)
class SignSample:
    """Đại diện cho một mẫu dữ liệu đã được tiền xử lý."""

    sample_id: str
    features: torch.Tensor
    token_ids: torch.Tensor
    translation: str


class How2SignDataset(Dataset[SignSample]):
    """Quản lý dữ liệu I3D và văn bản tiếng Anh của How2Sign."""

    def __init__(
        self,
        records: list[ManifestRecord],
        dataset_root: str | Path,
        tokenizer: SentencePieceTokenizer,
        feature_processor: I3DFeatureProcessor,
        max_target_length: int = 128,
    ) -> None:

        if not records:
            raise ValueError("Danh sách bản ghi không được để trống.")

        if max_target_length <= 0:
            raise ValueError("Độ dài mục tiêu tối đa phải lớn hơn 0.")

        self.dataset_root = Path(dataset_root)

        self.feature_processor = feature_processor

        self.max_target_length = max_target_length

        self.pad_id = tokenizer.pad_id

        self.bos_id = tokenizer.bos_id

        self.eos_id = tokenizer.eos_id

        # Đảm bảo mỗi Dataset chỉ chứa một tập dữ liệu
        splits = {record.split for record in records}

        if len(splits) != 1:
            raise ValueError("Dataset không được chứa nhiều tập dữ liệu.")

        self.split = records[0].split

        self.original_size = len(records)

        self.records: list[ManifestRecord] = []

        self.encoded_targets: list[list[int]] = []

        self.excluded_ids: list[str] = []

        # Mã hóa văn bản một lần khi khởi tạo Dataset
        for record in records:
            token_ids = tokenizer.encode(
                record.translation,
                add_bos=True,
                add_eos=True,
            )

            if len(token_ids) < 3:
                raise ValueError(f"Chuỗi token không hợp lệ: {record.id}")

            if token_ids[0] != self.bos_id:
                raise ValueError(f"Thiếu BOS token: {record.id}")

            if token_ids[-1] != self.eos_id:
                raise ValueError(f"Thiếu EOS token: {record.id}")

            # Decoder input và target được dịch một vị trí
            decoder_length = len(token_ids) - 1

            # Chỉ loại mẫu vượt giới hạn khỏi tập huấn luyện
            if self.split == "train" and decoder_length > self.max_target_length:
                self.excluded_ids.append(record.id)

                continue

            self.records.append(record)

            self.encoded_targets.append(token_ids)

        if not self.records:
            raise ValueError("Không còn mẫu hợp lệ sau khi lọc dữ liệu.")

    def __len__(self) -> int:
        """Trả về số mẫu có thể sử dụng."""

        return len(self.records)

    def __getitem__(self, index: int) -> SignSample:
        """Đọc và xử lý một mẫu dữ liệu."""

        record = self.records[index]

        feature_path = record.get_i3d_path(self.dataset_root)

        # Chỉ đọc đặc trưng khi mẫu được yêu cầu
        features = self.feature_processor.load(feature_path)

        # Chuyển token ID thành tensor số nguyên
        token_ids = torch.tensor(
            self.encoded_targets[index],
            dtype=torch.long,
        )

        return SignSample(
            sample_id=record.id,
            features=features,
            token_ids=token_ids,
            translation=record.translation,
        )

    @property
    def excluded_count(self) -> int:
        """Trả về số mẫu bị loại do vượt giới hạn."""

        return len(self.excluded_ids)

    def get_source_lengths(self) -> list[int]:
        """Lấy độ dài ước lượng phục vụ phân nhóm theo độ dài."""

        return [
            min(
                record.metadata_length,
                self.feature_processor.max_source_length,
            )
            for record in self.records
        ]

    def get_target_lengths(self) -> list[int]:
        """Lấy độ dài thực tế của chuỗi Decoder."""

        return [len(token_ids) - 1 for token_ids in self.encoded_targets]

    def __repr__(self) -> str:
        """Hiển thị thông tin tổng quan của Dataset."""

        return (
            f"How2SignDataset("
            f"split='{self.split}', "
            f"original_size={self.original_size}, "
            f"usable_samples={len(self)}, "
            f"excluded_samples={self.excluded_count}, "
            f"max_target_length={self.max_target_length})"
        )
