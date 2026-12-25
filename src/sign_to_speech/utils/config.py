"""Quản lý cấu hình và đường dẫn của dự án Sign-to-Text-Speech."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

# Thư mục gốc khi chạy dự án từ source code
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_yaml(config_path: str | Path) -> dict[str, Any]:
    """Đọc và kiểm tra cấu hình từ tệp YAML.

    Args:
        config_path: Đường dẫn đến tệp YAML.

    Returns:
        Dictionary chứa nội dung cấu hình.

    Raises:
        FileNotFoundError: Không tìm thấy tệp cấu hình.
        ValueError: Nội dung hoặc định dạng YAML không hợp lệ.
    """

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {path}")

    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"Định dạng tệp cấu hình không hợp lệ: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as error:
        raise ValueError(f"Lỗi cú pháp YAML trong tệp {path}: {error}") from error

    if not isinstance(config, dict) or not config:
        raise ValueError(f"Cấu hình phải là dictionary không rỗng: {path}")

    return config


def resolve_path(
    path: str | Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Chuyển đường dẫn tương đối thành đường dẫn tuyệt đối."""

    resolved_path = Path(path).expanduser()

    if not resolved_path.is_absolute():
        resolved_path = project_root / resolved_path

    return resolved_path.resolve()


@dataclass(frozen=True)
class ProjectPaths:
    """Quản lý các đường dẫn chính của dự án."""

    project_root: Path
    config_dir: Path

    data_dir: Path
    raw_data_dir: Path
    interim_data_dir: Path
    processed_data_dir: Path
    samples_dir: Path

    checkpoint_dir: Path
    tokenizer_dir: Path
    speech_units_dir: Path

    output_dir: Path
    log_dir: Path
    metrics_dir: Path
    figures_dir: Path
    predictions_dir: Path
    audio_output_dir: Path


def get_project_paths(
    project_root: str | Path = PROJECT_ROOT,
    env_file: str | Path | None = None,
) -> ProjectPaths:
    """Khởi tạo đường dẫn dự án từ biến môi trường và tệp .env."""

    root = Path(project_root).expanduser().resolve()

    env_path = resolve_path(env_file, root) if env_file is not None else root / ".env"

    env_config = dotenv_values(env_path, encoding="utf-8") if env_path.is_file() else {}

    def get_path(
        key: str,
        default: str | Path,
    ) -> Path:
        """Ưu tiên biến môi trường, sau đó đến .env và giá trị mặc định."""

        value = os.environ.get(key) or env_config.get(key) or default

        return resolve_path(value, root)

    data_dir = get_path("DATA_DIR", "data")

    output_dir = get_path("OUTPUT_DIR", "outputs")

    return ProjectPaths(
        project_root=root,
        config_dir=get_path("CONFIG_DIR", "configs"),
        data_dir=data_dir,
        raw_data_dir=get_path(
            "RAW_DATA_DIR",
            data_dir / "raw",
        ),
        interim_data_dir=get_path(
            "INTERIM_DATA_DIR",
            data_dir / "interim",
        ),
        processed_data_dir=get_path(
            "PROCESSED_DATA_DIR",
            data_dir / "processed",
        ),
        samples_dir=get_path(
            "SAMPLES_DIR",
            data_dir / "samples",
        ),
        checkpoint_dir=get_path(
            "CHECKPOINT_DIR",
            "checkpoints",
        ),
        tokenizer_dir=get_path(
            "TOKENIZER_DIR",
            data_dir / "tokenizers",
        ),
        speech_units_dir=get_path(
            "SPEECH_UNITS_DIR",
            data_dir / "speech_units",
        ),
        output_dir=output_dir,
        log_dir=get_path(
            "LOG_DIR",
            output_dir / "logs",
        ),
        metrics_dir=get_path(
            "METRICS_DIR",
            output_dir / "metrics",
        ),
        figures_dir=get_path(
            "FIGURES_DIR",
            output_dir / "figures",
        ),
        predictions_dir=get_path(
            "PREDICTIONS_DIR",
            output_dir / "predictions",
        ),
        audio_output_dir=get_path(
            "AUDIO_OUTPUT_DIR",
            output_dir / "audio",
        ),
    )


def load_data_config(
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Đọc cấu hình dữ liệu How2Sign."""

    directory = (
        resolve_path(config_dir) if config_dir is not None else get_project_paths().config_dir
    )

    return load_yaml(directory / "data" / "how2sign.yaml")


def load_tokenizer_config(
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Đọc cấu hình SentencePiece."""

    directory = (
        resolve_path(config_dir) if config_dir is not None else get_project_paths().config_dir
    )

    return load_yaml(directory / "data" / "tokenizer.yaml")
