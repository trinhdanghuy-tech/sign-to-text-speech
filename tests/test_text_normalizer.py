"""Kiểm thử chuẩn hóa văn bản tiếng Anh."""

import pytest

from sign_to_speech.preprocessing.text_normalizer import (
    TextNormalizer,
)


@pytest.fixture
def normalizer() -> TextNormalizer:
    """Khởi tạo bộ chuẩn hóa mặc định."""

    return TextNormalizer()


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        ("Hello world.", "Hello world."),
        ("   Hello world.   ", "Hello world."),
        ("Hello     everyone!", "Hello everyone!"),
        ("Hello\nworld.", "Hello world."),
        ("Hello\tworld.", "Hello world."),
        ("I’m a student.", "I'm a student."),
        ("You’re welcome.", "You're welcome."),
        ("I don’t know.", "I don't know."),
        ("Iâ\x80\x99m happy.", "I'm happy."),
        ("I have 2 apples.", "I have 2 apples."),
        ("This is Â¾.", "This is ¾."),
        ("Café and milk.", "Café and milk."),
        ("", ""),
        ("     ", ""),
        ("ASL", "ASL"),
    ],
)
def test_normalization(
    normalizer: TextNormalizer,
    original: str,
    expected: str,
) -> None:
    """Kiểm tra các trường hợp chuẩn hóa thường gặp."""

    assert normalizer(original) == expected


def test_idempotence(normalizer: TextNormalizer) -> None:
    """Kiểm tra tính ổn định khi chuẩn hóa nhiều lần."""

    text = "  Iâ\x80\x99m     learning ASL.  "

    first = normalizer(text)

    second = normalizer(first)

    assert first == second


def test_preserve_case(normalizer: TextNormalizer) -> None:
    """Kiểm tra bảo toàn chữ hoa."""

    assert normalizer("Hello ASL") == "Hello ASL"


def test_lowercase() -> None:
    """Kiểm tra chuyển đổi sang chữ thường."""

    normalizer = TextNormalizer(preserve_case=False)

    assert normalizer("Hello ASL") == "hello asl"


def test_unicode_normalization(
    normalizer: TextNormalizer,
) -> None:
    """Kiểm tra chuẩn hóa Unicode NFC."""

    assert normalizer("Cafe\u0301") == "Café"


def test_normalize_batch(
    normalizer: TextNormalizer,
) -> None:
    """Kiểm tra chuẩn hóa nhiều câu."""

    texts = [
        "  Hello.  ",
        "I’m happy.",
        "Good   morning.",
    ]

    expected = [
        "Hello.",
        "I'm happy.",
        "Good morning.",
    ]

    assert normalizer.normalize_batch(texts) == expected


def test_invalid_unicode_form() -> None:
    """Kiểm tra định dạng Unicode không hợp lệ."""

    with pytest.raises(ValueError):
        TextNormalizer(unicode_normalization="INVALID")


@pytest.mark.parametrize("value", [None, 123, 1.5, [], {}])
def test_invalid_input(
    normalizer: TextNormalizer,
    value,
) -> None:
    """Kiểm tra đầu vào không phải chuỗi."""

    with pytest.raises(TypeError):
        normalizer(value)
