"""Quản lý lịch sử và kết quả thực nghiệm huấn luyện."""

import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any


class TrainingHistory:
    """Quản lý lịch sử huấn luyện theo epoch."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> list[dict[str, Any]]:
        """Trả về bản sao lịch sử huấn luyện."""

        return deepcopy(self._records)

    @property
    def last_epoch(self) -> int:
        """Trả về epoch gần nhất."""

        if not self._records:
            return 0

        return self._records[-1]["epoch"]

    def append(
        self,
        record: dict[str, Any],
    ) -> None:
        """Thêm kết quả của một epoch."""

        if not isinstance(record, dict):
            raise TypeError("History record must be a dictionary.")

        required_fields = (
            "epoch",
            "global_step",
            "train_loss",
        )

        for field in required_fields:
            if field not in record:
                raise ValueError(f"Missing required field: {field}")

        epoch = record["epoch"]

        if type(epoch) is not int or epoch < 1:
            raise ValueError("Epoch must be a positive integer.")

        if epoch <= self.last_epoch:
            raise ValueError("Epoch must be strictly increasing.")

        global_step = record["global_step"]

        if type(global_step) is not int or global_step < 0:
            raise ValueError("Invalid global step.")

        if self._records and global_step < self._records[-1]["global_step"]:
            raise ValueError("Global step cannot decrease.")

        for key, value in record.items():
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite metric: {key}")

        self._records.append(deepcopy(record))

    def get_best(
        self,
        metric: str = "val_loss",
        mode: str = "min",
    ) -> dict[str, Any] | None:
        """Tìm epoch có metric tốt nhất."""

        if mode not in {"min", "max"}:
            raise ValueError("Mode must be min or max.")

        valid_records = [record for record in self._records if record.get(metric) is not None]

        if not valid_records:
            return None

        if mode == "min":
            best = min(
                valid_records,
                key=lambda record: record[metric],
            )

        else:
            best = max(
                valid_records,
                key=lambda record: record[metric],
            )

        return deepcopy(best)

    def save_json(
        self,
        path: str | Path,
    ) -> None:
        """Lưu lịch sử dưới dạng JSON."""

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        content = json.dumps(
            self._records,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

        temporary = path.with_suffix(path.suffix + ".tmp")

        try:
            temporary.write_text(
                content + "\n",
                encoding="utf-8",
            )

            temporary.replace(path)

        finally:
            temporary.unlink(missing_ok=True)

    def save_csv(
        self,
        path: str | Path,
    ) -> None:
        """Lưu lịch sử dưới dạng CSV."""

        if not self._records:
            raise ValueError("Cannot save empty CSV history.")

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fieldnames = list(dict.fromkeys(key for record in self._records for key in record))

        temporary = path.with_suffix(path.suffix + ".tmp")

        try:
            with temporary.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=fieldnames,
                )

                writer.writeheader()

                writer.writerows(self._records)

            temporary.replace(path)

        finally:
            temporary.unlink(missing_ok=True)

    def load_records(
        self,
        records: list[dict[str, Any]],
    ) -> None:
        """Khôi phục lịch sử từ checkpoint."""

        if not isinstance(records, list):
            raise TypeError("History records must be a list.")

        restored = TrainingHistory()

        for record in records:
            restored.append(record)

        self._records = restored.records

    @classmethod
    def from_json(
        cls,
        path: str | Path,
    ) -> "TrainingHistory":
        """Đọc lịch sử từ tệp JSON."""

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        records = json.loads(path.read_text(encoding="utf-8"))

        history = cls()

        history.load_records(records)

        return history
