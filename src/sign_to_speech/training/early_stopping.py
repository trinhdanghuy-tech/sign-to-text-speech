"""Cơ chế dừng huấn luyện sớm."""

import math
from typing import Any


class EarlyStopping:
    """Theo dõi mức độ cải thiện của validation metric."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0001,
        mode: str = "min",
        enabled: bool = True,
    ) -> None:

        if type(patience) is not int or patience < 1:
            raise ValueError("Patience must be positive.")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid min_delta.")

        if mode not in {"min", "max"}:
            raise ValueError("Unsupported mode.")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.enabled = enabled

        self.best_score: float | None = None
        self.best_epoch: int | None = None

        self.counter = 0
        self.should_stop = False

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
    ) -> "EarlyStopping":
        """Khởi tạo từ cấu hình YAML."""

        return cls(
            patience=config["patience"],
            min_delta=config["min_delta"],
            mode=config["mode"],
            enabled=config["enabled"],
        )

    def is_improvement(
        self,
        score: float,
    ) -> bool:
        """Kiểm tra mức cải thiện của metric."""

        if self.best_score is None:
            return True

        if self.mode == "min":
            return score < self.best_score - self.min_delta

        return score > self.best_score + self.min_delta

    def update(
        self,
        score: float,
        epoch: int,
    ) -> bool:
        """Cập nhật trạng thái sau mỗi lần validation."""

        if not math.isfinite(score):
            raise ValueError("Metric must be finite.")

        if type(epoch) is not int or epoch < 1:
            raise ValueError("Epoch must be positive.")

        improved = self.is_improvement(score)

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0

        else:
            self.counter += 1

        self.should_stop = self.enabled and self.counter >= self.patience

        return improved

    def state_dict(self) -> dict[str, Any]:
        """Xuất trạng thái Early Stopping."""

        return {
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "should_stop": self.should_stop,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "enabled": self.enabled,
        }

    def load_state_dict(
        self,
        state: dict[str, Any],
    ) -> None:
        """Khôi phục trạng thái từ checkpoint."""

        for key in (
            "patience",
            "min_delta",
            "mode",
            "enabled",
        ):
            if state[key] != getattr(self, key):
                raise ValueError(f"Early stopping config mismatch: {key}")

        self.best_score = state["best_score"]
        self.best_epoch = state["best_epoch"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]
