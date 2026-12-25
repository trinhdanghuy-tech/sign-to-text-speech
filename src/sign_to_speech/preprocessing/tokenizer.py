"""Mã hóa và giải mã văn bản bằng SentencePiece."""

from pathlib import Path

import sentencepiece as spm


class SentencePieceTokenizer:
    """Quản lý tokenizer SentencePiece đã được huấn luyện."""

    def __init__(self, model_path: str | Path) -> None:

        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tokenizer: {self.model_path}")

        self.processor = spm.SentencePieceProcessor()

        self.processor.load_from_serialized_proto(self.model_path.read_bytes())

    @property
    def vocab_size(self) -> int:
        """Trả về kích thước từ vựng."""

        return self.processor.get_piece_size()

    @property
    def pad_id(self) -> int:
        """ID của token padding."""

        return self.processor.pad_id()

    @property
    def unk_id(self) -> int:
        """ID của token chưa biết."""

        return self.processor.unk_id()

    @property
    def bos_id(self) -> int:
        """ID của token bắt đầu câu."""

        return self.processor.bos_id()

    @property
    def eos_id(self) -> int:
        """ID của token kết thúc câu."""

        return self.processor.eos_id()

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Chuyển đổi câu tiếng Anh thành chuỗi token ID."""

        if not isinstance(text, str):
            raise TypeError("Văn bản đầu vào phải là chuỗi.")

        return self.processor.encode(
            text,
            out_type=int,
            add_bos=add_bos,
            add_eos=add_eos,
        )

    def encode_as_pieces(self, text: str) -> list[str]:
        """Chuyển đổi câu tiếng Anh thành các đơn vị từ con."""

        return self.processor.encode(
            text,
            out_type=str,
        )

    def encode_batch(
        self,
        texts: list[str],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[list[int]]:
        """Mã hóa một danh sách câu tiếng Anh."""

        return [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
            )
            for text in texts
        ]

    def decode(
        self,
        token_ids: list[int],
    ) -> str:
        """Giải mã chuỗi token ID thành văn bản tiếng Anh."""

        cleaned_ids = []

        for token_id in token_ids:
            if token_id == self.eos_id:
                break

            if token_id in (self.pad_id, self.bos_id):
                continue

            cleaned_ids.append(int(token_id))

        return self.processor.decode(cleaned_ids)

    def decode_batch(
        self,
        batch_ids: list[list[int]],
    ) -> list[str]:
        """Giải mã nhiều chuỗi token ID."""

        return [self.decode(token_ids) for token_ids in batch_ids]

    def id_to_piece(self, token_id: int) -> str:
        """Chuyển đổi một token ID thành đơn vị từ con."""

        if not 0 <= token_id < self.vocab_size:
            raise ValueError(f"Token ID không hợp lệ: {token_id}")

        return self.processor.id_to_piece(token_id)

    def __len__(self) -> int:
        """Trả về kích thước từ vựng."""

        return self.vocab_size
