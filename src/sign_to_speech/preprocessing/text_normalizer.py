"""Chuẩn hóa văn bản tiếng Anh cho bài toán dịch ngôn ngữ ký hiệu."""

import re
import unicodedata

# Các ký tự từng gặp lỗi mã hóa trong dữ liệu How2Sign
EXPECTED_UNICODE_CHARACTERS = (
    "’",
    "‘",
    "“",
    "”",
    "–",
    "—",
    "…",
    "½",
    "¾",
    "¼",
    "é",
    "æ",
    "´",
    "\u00a0",
)


# Ánh xạ các chuỗi bị lỗi mã hóa về ký tự Unicode ban đầu
MOJIBAKE_REPLACEMENTS = {
    character.encode("utf-8").decode("latin-1"): character
    for character in EXPECTED_UNICODE_CHARACTERS
}


# Chuẩn hóa dấu câu
PUNCTUATION_REPLACEMENTS = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "\u00a0": " ",
    }
)


class TextNormalizer:
    """Chuẩn hóa văn bản tiếng Anh trước khi mã hóa token."""

    def __init__(
        self,
        unicode_normalization: str = "NFC",
        normalize_whitespace: bool = True,
        preserve_case: bool = True,
    ) -> None:

        valid_forms = {"NFC", "NFD", "NFKC", "NFKD"}

        if unicode_normalization not in valid_forms:
            raise ValueError(f"Định dạng Unicode không hợp lệ: {unicode_normalization}")

        self.unicode_normalization = unicode_normalization

        self.normalize_whitespace = normalize_whitespace

        self.preserve_case = preserve_case

    @staticmethod
    def repair_encoding(text: str) -> str:
        """Khôi phục các chuỗi ký tự bị lỗi mã hóa đã nhận diện."""

        for incorrect, correct in MOJIBAKE_REPLACEMENTS.items():
            text = text.replace(incorrect, correct)

        return text

    def normalize(self, text: str) -> str:
        """Chuẩn hóa một câu tiếng Anh."""

        if not isinstance(text, str):
            raise TypeError("Văn bản đầu vào phải là chuỗi.")

        # Khôi phục ký tự bị lỗi mã hóa
        text = self.repair_encoding(text)

        # Chuẩn hóa Unicode
        text = unicodedata.normalize(
            self.unicode_normalization,
            text,
        )

        # Chuẩn hóa dấu câu
        text = text.translate(PUNCTUATION_REPLACEMENTS)

        # Chuẩn hóa khoảng trắng
        if self.normalize_whitespace:
            text = re.sub(r"\s+", " ", text)

        # Giữ nguyên hoặc chuyển đổi chữ hoa
        if not self.preserve_case:
            text = text.lower()

        return text.strip()

    def normalize_batch(self, texts: list[str]) -> list[str]:
        """Chuẩn hóa danh sách các câu tiếng Anh."""

        return [self.normalize(text) for text in texts]

    def __call__(self, text: str) -> str:
        """Cho phép gọi đối tượng như một hàm."""

        return self.normalize(text)
