"""Kiểm thử hệ thống ghi nhật ký."""

import logging
from pathlib import Path

import pytest

from sign_to_speech.utils.logger import get_logger


@pytest.fixture(autouse=True)
def cleanup_logger():
    """Đóng các handler được tạo trong quá trình kiểm thử."""

    yield

    logger = logging.getLogger("sign_to_speech.test")

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()


def test_create_logger() -> None:
    """Kiểm tra khởi tạo logger."""

    logger = get_logger("test")

    assert isinstance(logger, logging.Logger)
    assert logger.name == "sign_to_speech.test"
    assert logger.level == logging.INFO
    assert not logger.propagate


def test_logging_to_console(capsys) -> None:
    """Kiểm tra hiển thị nhật ký trên terminal."""

    logger = get_logger("test")

    logger.info("Hello How2Sign")

    captured = capsys.readouterr()

    assert "Hello How2Sign" in captured.out
    assert "INFO" in captured.out


def test_logging_to_file(tmp_path: Path) -> None:
    """Kiểm tra ghi nhật ký vào file."""

    logger = get_logger(
        "test",
        log_dir=tmp_path,
        console=False,
    )

    logger.info("Training started")

    log_path = tmp_path / "test.log"

    assert log_path.is_file()

    content = log_path.read_text(encoding="utf-8")

    assert "Training started" in content


def test_vietnamese_logging(tmp_path: Path) -> None:
    """Kiểm tra khả năng ghi tiếng Việt."""

    logger = get_logger(
        "test",
        log_dir=tmp_path,
        console=False,
    )

    logger.info("Bắt đầu huấn luyện mô hình.")

    content = (tmp_path / "test.log").read_text(encoding="utf-8")

    assert "Bắt đầu huấn luyện mô hình." in content


def test_create_nested_log_directory(tmp_path: Path) -> None:
    """Kiểm tra tự động tạo thư mục lưu log."""

    log_dir = tmp_path / "outputs" / "logs"

    get_logger("test", log_dir=log_dir)

    assert log_dir.is_dir()
    assert (log_dir / "test.log").is_file()


def test_no_duplicate_handlers(tmp_path: Path) -> None:
    """Kiểm tra không tạo handler trùng lặp."""

    get_logger("test", log_dir=tmp_path)

    logger = get_logger("test", log_dir=tmp_path)

    assert len(logger.handlers) == 2

    logger.info("Unique message")

    content = (tmp_path / "test.log").read_text(encoding="utf-8")

    assert content.count("Unique message") == 1


def test_log_level_filtering(capsys) -> None:
    """Kiểm tra khả năng lọc theo mức độ."""

    logger = get_logger("test", level="WARNING")

    logger.info("Hidden message")
    logger.warning("Visible message")

    captured = capsys.readouterr()

    assert "Hidden message" not in captured.out
    assert "Visible message" in captured.out


def test_invalid_log_level() -> None:
    """Kiểm tra mức ghi nhật ký không hợp lệ."""

    with pytest.raises(ValueError):
        get_logger("test", level="INVALID")


def test_empty_logger_name() -> None:
    """Kiểm tra tên logger rỗng."""

    with pytest.raises(ValueError):
        get_logger("")


def test_invalid_logger_name() -> None:
    """Kiểm tra tên logger chứa ký tự đường dẫn."""

    with pytest.raises(ValueError):
        get_logger("../test")


def test_missing_output_destination() -> None:
    """Kiểm tra trường hợp không có nơi ghi nhật ký."""

    with pytest.raises(ValueError):
        get_logger("test", console=False)
