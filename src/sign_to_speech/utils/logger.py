"""Quản lý nhật ký thực thi của dự án."""

import logging
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_dir: str | Path | None = None,
    level: str = "INFO",
    console: bool = True,
) -> logging.Logger:
    """Khởi tạo logger cho một thành phần của dự án.

    Args:
        name: Tên thành phần cần ghi nhật ký.
        log_dir: Thư mục lưu tệp nhật ký.
        level: Mức ghi nhật ký.
        console: Có hiển thị nhật ký trên terminal hay không.

    Returns:
        Logger đã được cấu hình.
    """

    if not name or not name.strip():
        raise ValueError("Tên logger không được để trống.")

    if any(character in name for character in ("/", "\\", ":")):
        raise ValueError("Tên logger không được chứa ký tự đường dẫn.")

    level = level.upper()

    valid_levels = {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }

    if level not in valid_levels:
        raise ValueError(f"Mức ghi nhật ký không hợp lệ: {level}")

    if not console and log_dir is None:
        raise ValueError("Cần bật console hoặc cung cấp thư mục lưu log.")

    logger = logging.getLogger(f"sign_to_speech.{name}")

    logger.setLevel(level)

    # Tránh ghi trùng thông qua root logger
    logger.propagate = False

    # Loại bỏ handler cũ khi khởi tạo lại
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt=LOG_FORMAT,
        datefmt=DATE_FORMAT,
    )

    # Hiển thị nhật ký trên terminal
    if console:
        console_handler = logging.StreamHandler(sys.stdout)

        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)

    # Lưu nhật ký vào tệp
    if log_dir is not None:
        directory = Path(log_dir)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        log_path = directory / f"{name}.log"

        file_handler = logging.FileHandler(
            filename=log_path,
            mode="a",
            encoding="utf-8",
        )

        file_handler.setFormatter(formatter)

        logger.addHandler(file_handler)

    return logger
