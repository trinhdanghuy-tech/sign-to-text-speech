"""Quản lý lưu và khôi phục checkpoint huấn luyện."""

import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sign_to_speech.training.early_stopping import EarlyStopping

CHECKPOINT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    """Lưu trạng thái sinh số ngẫu nhiên."""

    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "name": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }


def restore_rng_state(
    state: dict[str, Any],
) -> None:
    """Khôi phục trạng thái sinh số ngẫu nhiên."""

    random.setstate(state["python"])

    numpy_state = state["numpy"]

    np.random.set_state(
        (
            numpy_state["name"],
            np.asarray(
                numpy_state["keys"],
                dtype=np.uint32,
            ),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )

    torch.set_rng_state(state["torch"].cpu())

    if torch.cuda.is_available() and state["cuda"] is not None:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count mismatch.")

        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def atomic_save(
    state: dict[str, Any],
    path: Path,
) -> None:
    """Lưu checkpoint thông qua tệp tạm."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=path.name,
        suffix=".tmp",
        delete=False,
    ) as file:
        temp_path = Path(file.name)

    try:
        torch.save(state, temp_path)

        os.replace(temp_path, path)

    finally:
        temp_path.unlink(missing_ok=True)


class CheckpointManager:
    """Quản lý checkpoint tốt nhất và gần nhất."""

    def __init__(
        self,
        directory: str | Path,
        keep_last_n: int = 2,
    ) -> None:

        if type(keep_last_n) is not int or keep_last_n < 1:
            raise ValueError("keep_last_n must be positive.")

        self.directory = Path(directory)

        self.keep_last_n = keep_last_n

        self.directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    @property
    def best_path(self) -> Path:
        return self.directory / "best.pt"

    @property
    def last_path(self) -> Path:
        return self.directory / "last.pt"

    def save(
        self,
        state: dict[str, Any],
        *,
        is_best: bool = False,
        save_last: bool = True,
        save_periodic: bool = True,
    ) -> None:
        """Lưu checkpoint theo chiến lược cấu hình."""

        epoch = state["epoch"]

        if type(epoch) is not int or epoch < 1:
            raise ValueError("Invalid checkpoint epoch.")

        if save_last:
            atomic_save(
                state,
                self.last_path,
            )

        if is_best:
            atomic_save(
                state,
                self.best_path,
            )

        if save_periodic:
            path = self.directory / f"epoch_{epoch:03d}.pt"

            atomic_save(
                state,
                path,
            )

            self.cleanup()

    def cleanup(self) -> None:
        """Chỉ giữ các checkpoint định kỳ gần nhất."""

        checkpoints = sorted(
            (
                path
                for path in self.directory.glob("epoch_*.pt")
                if path.stem.removeprefix("epoch_").isdigit()
            ),
            key=lambda path: int(path.stem.removeprefix("epoch_")),
        )

        for path in checkpoints[: -self.keep_last_n]:
            path.unlink(missing_ok=True)

    @staticmethod
    def load(
        path: str | Path,
    ) -> dict[str, Any]:
        """Đọc checkpoint về CPU."""

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(state, dict):
            raise ValueError("Invalid checkpoint format.")

        if state.get("version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint version.")

        return state


def build_checkpoint(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    early_stopping: EarlyStopping,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
    metrics: dict[str, Any],
    history: list[dict[str, Any]],
    tokenizer_sha256: str,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Thu thập trạng thái huấn luyện cuối epoch."""

    return {
        "version": CHECKPOINT_VERSION,
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "early_stopping": early_stopping.state_dict(),
        "config": config,
        "metrics": metrics,
        "history": history,
        "tokenizer_sha256": tokenizer_sha256,
        "rng_state": capture_rng_state(),
        "generator_state": (generator.get_state() if generator is not None else None),
    }


def restore_checkpoint(
    *,
    state: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    early_stopping: EarlyStopping,
    tokenizer_sha256: str,
    generator: torch.Generator | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Khôi phục trạng thái huấn luyện."""

    if state["tokenizer_sha256"] != tokenizer_sha256:
        raise ValueError("Tokenizer SHA256 mismatch.")

    if state["generator_state"] is not None and generator is None:
        raise ValueError("DataLoader generator is required.")

    model.load_state_dict(
        state["model"],
        strict=True,
    )

    optimizer.load_state_dict(state["optimizer"])

    scheduler.load_state_dict(state["scheduler"])

    scaler.load_state_dict(state["scaler"])

    early_stopping.load_state_dict(state["early_stopping"])

    if restore_rng:
        restore_rng_state(state["rng_state"])

    if generator is not None and state["generator_state"] is not None:
        generator.set_state(state["generator_state"])

    return {
        "start_epoch": state["epoch"] + 1,
        "global_step": state["global_step"],
        "history": state["history"],
        "metrics": state["metrics"],
    }
