"""Kiểm thử module quản lý cấu hình dự án."""

from pathlib import Path

import pytest

from sign_to_speech.utils.config import (
    PROJECT_ROOT,
    get_project_paths,
    load_data_config,
    load_tokenizer_config,
    load_yaml,
    resolve_path,
)


def test_project_root() -> None:
    """Kiểm tra thư mục gốc của dự án."""

    assert PROJECT_ROOT.is_dir()
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "configs").is_dir()


def test_load_valid_yaml(tmp_path: Path) -> None:
    """Kiểm tra đọc tệp YAML hợp lệ."""

    config_path = tmp_path / "valid.yaml"

    config_path.write_text(
        "dataset:\n  name: How2Sign\n  input_dim: 1024\n",
        encoding="utf-8",
    )

    config = load_yaml(config_path)

    assert config["dataset"]["name"] == "How2Sign"
    assert config["dataset"]["input_dim"] == 1024


def test_missing_yaml(tmp_path: Path) -> None:
    """Kiểm tra trường hợp không tìm thấy tệp."""

    with pytest.raises(FileNotFoundError):
        load_yaml(tmp_path / "missing.yaml")


def test_empty_yaml(tmp_path: Path) -> None:
    """Kiểm tra tệp YAML rỗng."""

    config_path = tmp_path / "empty.yaml"

    config_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError):
        load_yaml(config_path)


def test_invalid_yaml(tmp_path: Path) -> None:
    """Kiểm tra cú pháp YAML không hợp lệ."""

    config_path = tmp_path / "invalid.yaml"

    config_path.write_text(
        "dataset: [invalid",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_yaml(config_path)


def test_invalid_extension(tmp_path: Path) -> None:
    """Kiểm tra phần mở rộng không hợp lệ."""

    config_path = tmp_path / "config.txt"

    config_path.write_text(
        "name: How2Sign",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_yaml(config_path)


def test_yaml_list_root(tmp_path: Path) -> None:
    """Kiểm tra danh sách ở cấp gốc YAML."""

    config_path = tmp_path / "list.yaml"

    config_path.write_text(
        "- item1\n- item2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_yaml(config_path)


def test_relative_path(tmp_path: Path) -> None:
    """Kiểm tra chuyển đổi đường dẫn tương đối."""

    result = resolve_path("data/raw", tmp_path)

    assert result == (tmp_path / "data" / "raw").resolve()


def test_absolute_path(tmp_path: Path) -> None:
    """Kiểm tra xử lý đường dẫn tuyệt đối."""

    absolute_path = tmp_path / "dataset"

    result = resolve_path(absolute_path)

    assert result == absolute_path.resolve()


def test_default_project_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra đường dẫn mặc định khi không có biến môi trường."""

    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("PROCESSED_DATA_DIR", raising=False)
    monkeypatch.delenv("TOKENIZER_DIR", raising=False)

    paths = get_project_paths(project_root=tmp_path)

    assert paths.data_dir == tmp_path / "data"

    assert paths.processed_data_dir == (tmp_path / "data" / "processed")

    assert paths.tokenizer_dir == (tmp_path / "data" / "tokenizers")


def test_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra đọc cấu hình từ tệp .env."""

    monkeypatch.delenv("DATA_DIR", raising=False)

    env_path = tmp_path / ".env"

    env_path.write_text(
        "DATA_DIR=custom_data\n",
        encoding="utf-8",
    )

    paths = get_project_paths(project_root=tmp_path)

    assert paths.data_dir == tmp_path / "custom_data"


def test_environment_priority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm tra biến môi trường có độ ưu tiên cao hơn tệp .env."""

    env_path = tmp_path / ".env"

    env_path.write_text(
        "DATA_DIR=env_data\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "DATA_DIR",
        "system_data",
    )

    paths = get_project_paths(project_root=tmp_path)

    assert paths.data_dir == tmp_path / "system_data"


def test_how2sign_config() -> None:
    """Kiểm tra cấu hình dữ liệu How2Sign."""

    config = load_data_config(PROJECT_ROOT / "configs")

    assert config["dataset"]["name"] == "How2Sign"

    assert config["features"]["primary"] == "i3d"

    assert config["features"]["i3d"]["input_dim"] == 1024

    assert config["preprocessing"]["max_source_length"] > 0

    assert config["text"]["max_target_length"] > 0

    assert sum(config["dataset"]["expected_samples"].values()) == 34377


def test_tokenizer_config() -> None:
    """Kiểm tra cấu hình tokenizer."""

    config = load_tokenizer_config(PROJECT_ROOT / "configs")

    assert config["tokenizer"]["model_type"] == "bpe"

    assert config["tokenizer"]["vocab_size"] > 0

    assert config["tokenizer"]["training_split"] == "train"


def test_special_token_ids() -> None:
    """Kiểm tra ID của các token đặc biệt."""

    config = load_tokenizer_config(PROJECT_ROOT / "configs")

    tokens = config["special_tokens"]

    token_ids = [
        tokens["pad_id"],
        tokens["unk_id"],
        tokens["bos_id"],
        tokens["eos_id"],
    ]

    assert token_ids == [0, 1, 2, 3]

    assert len(set(token_ids)) == 4
