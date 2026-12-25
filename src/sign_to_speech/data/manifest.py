"""Đọc và xác thực metadata JSONL của bộ dữ liệu How2Sign."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

VALID_SPLITS = frozenset({"train", "val", "test"})


@dataclass(frozen=True, slots=True)
class ManifestRecord:
    """Đại diện cho một mẫu dữ liệu How2Sign."""

    id: str
    split: str
    source_video_id: str

    i3d_path: str
    mediapipe_path: str

    translation: str

    metadata_length: int
    metadata_offset: int

    word_count: int
    char_count: int

    topic: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ManifestRecord":
        """Khởi tạo và kiểm tra một bản ghi từ dictionary."""

        if not isinstance(data, dict):
            raise TypeError("Bản ghi phải là dictionary.")

        required_fields = {
            "id",
            "split",
            "source_video_id",
            "i3d_path",
            "mediapipe_path",
            "translation",
            "metadata_length",
            "metadata_offset",
            "word_count",
            "char_count",
            "topic",
        }

        missing_fields = required_fields - data.keys()

        if missing_fields:
            raise ValueError(f"Thiếu trường dữ liệu: {sorted(missing_fields)}")

        string_fields = (
            "id",
            "split",
            "source_video_id",
            "i3d_path",
            "mediapipe_path",
            "translation",
        )

        for field in string_fields:
            value = data[field]

            if not isinstance(value, str):
                raise TypeError(f"Trường {field} phải là chuỗi.")

            if not value.strip():
                raise ValueError(f"Trường {field} không được để trống.")

        integer_fields = (
            "metadata_length",
            "metadata_offset",
            "word_count",
            "char_count",
            "topic",
        )

        for field in integer_fields:
            value = data[field]

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"Trường {field} phải là số nguyên.")

        if data["split"] not in VALID_SPLITS:
            raise ValueError(f"Tập dữ liệu không hợp lệ: {data['split']}")

        if data["metadata_length"] <= 0:
            raise ValueError("Độ dài chuỗi phải lớn hơn 0.")

        if data["word_count"] <= 0:
            raise ValueError("Số từ phải lớn hơn 0.")

        if data["char_count"] != len(data["translation"]):
            raise ValueError("Số ký tự không khớp với văn bản.")

        for field in ("i3d_path", "mediapipe_path"):
            validate_feature_path(
                data[field],
                data["id"],
            )

        return cls(**{field: data[field] for field in required_fields})

    def get_i3d_path(self, dataset_root: str | Path) -> Path:
        """Khôi phục đường dẫn tuyệt đối đến đặc trưng I3D."""

        return Path(dataset_root) / self.i3d_path

    def get_mediapipe_path(self, dataset_root: str | Path) -> Path:
        """Khôi phục đường dẫn tuyệt đối đến đặc trưng MediaPipe."""

        return Path(dataset_root) / self.mediapipe_path


def validate_feature_path(
    feature_path: str,
    sample_id: str,
) -> None:
    """Kiểm tra đường dẫn tương đối của một tệp đặc trưng."""

    path = PurePosixPath(feature_path)

    windows_path = PureWindowsPath(feature_path)

    if path.is_absolute() or windows_path.anchor:
        raise ValueError(f"Đường dẫn phải là đường dẫn tương đối: {feature_path}")

    if "\\" in feature_path:
        raise ValueError("Đường dẫn trong manifest phải sử dụng dấu /.")

    if ".." in path.parts:
        raise ValueError(f"Đường dẫn không hợp lệ: {feature_path}")

    if path.suffix != ".npy":
        raise ValueError(f"Tệp đặc trưng phải có định dạng .npy: {feature_path}")

    if path.stem != sample_id:
        raise ValueError(f"Tên tệp đặc trưng không khớp với ID: {sample_id}")


def calculate_sha256(file_path: str | Path) -> str:
    """Tính mã SHA-256 của một tệp."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp: {path}")

    checksum = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            checksum.update(chunk)

    return checksum.hexdigest()


def load_manifest(
    manifest_path: str | Path,
    expected_split: str | None = None,
    expected_count: int | None = None,
    expected_sha256: str | None = None,
) -> list[ManifestRecord]:
    """Đọc và xác thực toàn bộ tệp manifest JSONL.

    Args:
        manifest_path: Đường dẫn tới tệp JSONL.
        expected_split: Tập dữ liệu mong đợi.
        expected_count: Số lượng mẫu mong đợi.
        expected_sha256: Mã SHA-256 mong đợi.

    Returns:
        Danh sách các bản ghi đã được xác thực.
    """

    path = Path(manifest_path)

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy manifest: {path}")

    if path.suffix.lower() != ".jsonl":
        raise ValueError("Manifest phải có định dạng JSONL.")

    if expected_split is not None and expected_split not in VALID_SPLITS:
        raise ValueError(f"Tập dữ liệu không hợp lệ: {expected_split}")

    if expected_sha256 is not None:
        actual_sha256 = calculate_sha256(path)

        if actual_sha256 != expected_sha256:
            raise ValueError(f"SHA-256 không khớp với tệp {path.name}")

    records: list[ManifestRecord] = []

    seen_ids: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)

                record = ManifestRecord.from_dict(data)

            except (ValueError, TypeError) as error:
                raise ValueError(f"{path.name}, dòng {line_number}: {error}") from error

            if record.id in seen_ids:
                raise ValueError(f"ID trùng lặp tại dòng {line_number}: {record.id}")

            if expected_split is not None and record.split != expected_split:
                raise ValueError(f"Mẫu {record.id} thuộc sai tập dữ liệu.")

            seen_ids.add(record.id)

            records.append(record)

    if not records:
        raise ValueError(f"Manifest không chứa dữ liệu: {path.name}")

    if expected_count is not None and len(records) != expected_count:
        raise ValueError(
            f"Số mẫu không khớp trong {path.name}. "
            f"Mong đợi {expected_count}, thực tế {len(records)}."
        )

    return records
